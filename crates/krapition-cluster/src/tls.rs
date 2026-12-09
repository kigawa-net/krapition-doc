//! Optional mutual TLS (v0.2 §12): cluster CA + per-node leaf certs.
//!
//! Both sides present leaf certificates signed by the same cluster CA and
//! verify the peer against that CA with rustls' standard WebPKI verifier
//! (no custom fingerprint code). Use [`generate_cluster_ca`] and
//! [`issue_node_cert`] to mint test/local identities; production should
//! use a real CA workflow with the same [`TlsConfig`] shape.

use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct TlsConfig {
    /// Cluster CA certificate (DER) — the only trust root.
    pub ca_der: Vec<u8>,
    /// This node's leaf certificate chain (DER, single cert ok).
    pub cert_der: Vec<u8>,
    /// This node's private key (PKCS#8 DER).
    pub key_der: Vec<u8>,
}

/// Generate a cluster CA (self-signed, CA:true).
/// Returns the CA certificate object plus its key; use `.der()` for [`TlsConfig::ca_der`].
pub fn generate_cluster_ca() -> Result<(rcgen::Certificate, rcgen::KeyPair), rcgen::Error> {
    use rcgen::{BasicConstraints, CertificateParams, IsCa, KeyUsagePurpose};
    let mut params = CertificateParams::default();
    params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
    params.key_usages = vec![
        KeyUsagePurpose::KeyCertSign,
        KeyUsagePurpose::DigitalSignature,
    ];
    let key = rcgen::KeyPair::generate()?;
    let cert = params.self_signed(&key)?;
    Ok((cert, key))
}

/// CA certificate DER bytes for [`TlsConfig::ca_der`].
pub fn ca_der(ca_cert: &rcgen::Certificate) -> Vec<u8> {
    ca_cert.der().to_vec()
}

/// Issue a node leaf certificate (serverAuth + clientAuth, localhost SANs).
/// Returns (leaf cert DER, leaf key PKCS#8 DER).
pub fn issue_node_cert(
    ca_cert: &rcgen::Certificate,
    ca_key: &rcgen::KeyPair,
) -> Result<(Vec<u8>, Vec<u8>), rcgen::Error> {
    use rcgen::{CertificateParams, ExtendedKeyUsagePurpose, SanType};
    use std::net::IpAddr;
    let mut params = CertificateParams::new(vec!["localhost".to_string()])?;
    params.subject_alt_names.push(SanType::IpAddress(
        "127.0.0.1".parse::<IpAddr>().expect("loopback"),
    ));
    params.extended_key_usages = vec![
        ExtendedKeyUsagePurpose::ServerAuth,
        ExtendedKeyUsagePurpose::ClientAuth,
    ];
    let key = rcgen::KeyPair::generate()?;
    let leaf = params.signed_by(&key, ca_cert, ca_key)?;
    Ok((leaf.der().to_vec(), key.serialize_der()))
}

fn root_store(ca_der: &[u8]) -> Result<rustls::RootCertStore, rustls::Error> {
    use rustls::pki_types::CertificateDer;
    let mut roots = rustls::RootCertStore::empty();
    roots.add(CertificateDer::from(ca_der.to_vec()))?;
    Ok(roots)
}

fn ensure_provider() {
    use std::sync::OnceLock;
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        #[allow(deprecated)]
        let provider = rustls::crypto::ring::default_provider();
        let _ = provider.install_default();
    });
}

pub fn server_config(cfg: &TlsConfig) -> Result<rustls::ServerConfig, rustls::Error> {
    ensure_provider();
    use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
    use rustls::server::WebPkiClientVerifier;
    let roots = root_store(&cfg.ca_der)?;
    let verifier = WebPkiClientVerifier::builder(roots.into())
        .build()
        .map_err(|e| rustls::Error::General(format!("client verifier: {e:?}")))?;
    let certs = vec![CertificateDer::from(cfg.cert_der.clone())];
    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(cfg.key_der.clone()));
    rustls::ServerConfig::builder()
        .with_client_cert_verifier(verifier)
        .with_single_cert(certs, key)
}

pub fn client_config(cfg: &TlsConfig) -> Result<rustls::ClientConfig, rustls::Error> {
    ensure_provider();
    use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
    let roots = root_store(&cfg.ca_der)?;
    let certs = vec![CertificateDer::from(cfg.cert_der.clone())];
    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(cfg.key_der.clone()));
    rustls::ClientConfig::builder()
        .with_root_certificates(roots)
        .with_client_auth_cert(certs, key)
}

/// Server name used on loopback dials (matches the leaf SANs).
pub fn loopback_server_name() -> rustls::pki_types::ServerName<'static> {
    use std::convert::TryFrom;
    rustls::pki_types::ServerName::try_from("localhost")
        .expect("static name")
        .to_owned()
}

#[derive(Clone)]
pub struct TlsState {
    pub acceptor: tokio_rustls::TlsAcceptor,
    pub connector: tokio_rustls::TlsConnector,
    _ca: Arc<rustls::RootCertStore>,
}

impl TlsState {
    pub fn new(cfg: &TlsConfig) -> Result<Self, rustls::Error> {
        let roots = Arc::new(root_store(&cfg.ca_der)?);
        let server = server_config(cfg)?;
        let client = client_config(cfg)?;
        Ok(Self {
            acceptor: tokio_rustls::TlsAcceptor::from(Arc::new(server)),
            connector: tokio_rustls::TlsConnector::from(Arc::new(client)),
            _ca: roots,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{read_message, write_message};
    use krapition_protocol::Message;

    #[test]
    fn ca_and_leaves_have_distinct_identities() {
        let (ca_cert, ca_key) = generate_cluster_ca().unwrap();
        let (c1, _) = issue_node_cert(&ca_cert, &ca_key).unwrap();
        let (c2, _) = issue_node_cert(&ca_cert, &ca_key).unwrap();
        assert_ne!(c1, c2);
        assert!(!ca_der(&ca_cert).is_empty() && !c1.is_empty());
    }

    #[test]
    fn configs_build() {
        let (ca_cert, ca_key) = generate_cluster_ca().unwrap();
        let ca_der = ca_der(&ca_cert);
        let (cert_der, key_der) = issue_node_cert(&ca_cert, &ca_key).unwrap();
        let cfg = TlsConfig {
            ca_der,
            cert_der,
            key_der,
        };
        server_config(&cfg).unwrap();
        client_config(&cfg).unwrap();
    }

    #[tokio::test]
    async fn tls_echo_carries_framed_messages() {
        use tokio::net::{TcpListener, TcpStream};
        let (ca_cert, ca_key) = generate_cluster_ca().unwrap();
        let ca_der = ca_der(&ca_cert);
        let (s_cert, s_key) = issue_node_cert(&ca_cert, &ca_key).unwrap();
        let (c_cert, c_key) = issue_node_cert(&ca_cert, &ca_key).unwrap();
        let server_cfg = TlsConfig {
            ca_der: ca_der.clone(),
            cert_der: s_cert,
            key_der: s_key,
        };
        let client_cfg = TlsConfig {
            ca_der,
            cert_der: c_cert,
            key_der: c_key,
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let acceptor =
                tokio_rustls::TlsAcceptor::from(Arc::new(server_config(&server_cfg).unwrap()));
            let mut tls = acceptor.accept(stream).await.unwrap();
            read_message(&mut tls).await.unwrap()
        });
        let stream = TcpStream::connect(addr).await.unwrap();
        let connector =
            tokio_rustls::TlsConnector::from(Arc::new(client_config(&client_cfg).unwrap()));
        let mut tls = connector
            .connect(loopback_server_name(), stream)
            .await
            .unwrap();
        let src = [1u8; 32];
        let out = Message::Heartbeat {
            source: src,
            payload: krapition_protocol::HeartbeatPayload { known_peers: vec![] },
        };
        write_message(&mut tls, src, 0, 0, &out).await.unwrap();
        let back = server.await.unwrap();
        assert_eq!(back.source(), src);
    }

    #[tokio::test]
    async fn wrong_ca_is_rejected() {
        use tokio::net::{TcpListener, TcpStream};
        let (ca_cert, ca_key) = generate_cluster_ca().unwrap();
        let (s_cert, s_key) = issue_node_cert(&ca_cert, &ca_key).unwrap();
        let server_cfg = TlsConfig {
            ca_der: ca_der(&ca_cert),
            cert_der: s_cert,
            key_der: s_key,
        };
        // Attacker mints their own CA + leaf.
        let (evil_ca, evil_key) = generate_cluster_ca().unwrap();
        let (e_cert, e_key) = issue_node_cert(&evil_ca, &evil_key).unwrap();
        let evil_cfg = TlsConfig {
            ca_der: ca_der(&evil_ca),
            cert_der: e_cert,
            key_der: e_key,
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let acceptor =
                tokio_rustls::TlsAcceptor::from(Arc::new(server_config(&server_cfg).unwrap()));
            acceptor.accept(stream).await.map(|_| ()).map_err(|e| format!("{e:?}"))
        });
        let stream = TcpStream::connect(addr).await.unwrap();
        let connector =
            tokio_rustls::TlsConnector::from(Arc::new(client_config(&evil_cfg).unwrap()));
        let client = connector.connect(loopback_server_name(), stream).await;
        // Either side must fail: unknown-issuer alert.
        let server_res = server.await.unwrap();
        assert!(
            client.is_err() || server_res.is_err(),
            "rogue CA must be rejected"
        );
    }
}
