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

/// Loading a [`TlsConfig`] from DER files failed.
#[derive(Debug)]
pub enum LoadError {
    /// File read failed (missing file, I/O error).
    Io(std::io::Error),
    /// Private key file is readable beyond its owner (security-v0.2 §2).
    KeyPermissions { path: String, mode: u32 },
    /// A CA or leaf certificate is outside its validity window now.
    /// `which` is `"ca"` or `"leaf"`.
    OutsideValidity {
        which: String,
        not_before: String,
        not_after: String,
    },
    /// Bytes are not a usable CA/leaf/key triple.
    InvalidIdentity(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "tls file: {e}"),
            LoadError::KeyPermissions { path, mode } => write!(
                f,
                "private key {path} is group/other-readable (mode {mode:o}); chmod 600"
            ),
            LoadError::OutsideValidity {
                which,
                not_before,
                not_after,
            } => write!(
                f,
                "{which} certificate outside validity window ({not_before}..{not_after})"
            ),
            LoadError::InvalidIdentity(e) => write!(f, "invalid tls identity: {e}"),
        }
    }
}

impl std::error::Error for LoadError {}

impl TlsConfig {
    /// Load a cluster identity from DER files (security-v0.2 §2: production
    /// CA workflow shape). The private key file must be owner-only
    /// (mode `& 0o077 == 0` on Unix); both configs are built immediately so
    /// bad bytes fail here, not at first dial.
    pub fn load_from_files(
        ca_path: impl AsRef<std::path::Path>,
        cert_path: impl AsRef<std::path::Path>,
        key_path: impl AsRef<std::path::Path>,
    ) -> Result<Self, LoadError> {
        let ca_der = std::fs::read(ca_path.as_ref()).map_err(LoadError::Io)?;
        let cert_der = std::fs::read(cert_path.as_ref()).map_err(LoadError::Io)?;
        let key_der = std::fs::read(key_path.as_ref()).map_err(LoadError::Io)?;
        check_key_permissions(key_path.as_ref())?;
        check_validity(&ca_der, "ca")?;
        check_validity(&cert_der, "leaf")?;
        let cfg = Self {
            ca_der,
            cert_der,
            key_der,
        };
        server_config(&cfg).map_err(|e| LoadError::InvalidIdentity(format!("{e:?}")))?;
        client_config(&cfg).map_err(|e| LoadError::InvalidIdentity(format!("{e:?}")))?;
        Ok(cfg)
    }
}

/// SAN coverage failure (security-v0.2 operational rule: the leaf must
/// cover every address peers may dial).
#[derive(Debug)]
pub enum SanError {
    /// Certificate bytes (or its SAN extension) unparsable.
    Parse(String),
    /// At least one dial address has no matching SAN entry.
    Uncovered { addr: String, sans: Vec<String> },
}

impl std::fmt::Display for SanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SanError::Parse(e) => write!(f, "cannot parse certificate SANs: {e}"),
            SanError::Uncovered { addr, sans } => write!(
                f,
                "dial address {addr} not covered by leaf SANs {sans:?}"
            ),
        }
    }
}

impl std::error::Error for SanError {}

fn bytes_to_ip(b: &[u8]) -> Option<std::net::IpAddr> {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
    match b.len() {
        4 => Some(IpAddr::V4(Ipv4Addr::new(b[0], b[1], b[2], b[3]))),
        16 => {
            let mut octets = [0u8; 16];
            octets.copy_from_slice(b);
            Some(IpAddr::V6(Ipv6Addr::from(octets)))
        }
        _ => None,
    }
}

/// Verify a leaf certificate covers every address peers may dial
/// (security-v0.2 §2 operational rule). Exact match only, no wildcards:
/// IP literals match IP SANs, anything else matches DNS SANs
/// case-insensitively (like WebPKI). Deployment/CI hook: run against the
/// production dial addresses before rollout. An empty `addrs` list
/// trivially passes.
pub fn check_san_coverage(cert_der: &[u8], addrs: &[&str]) -> Result<(), SanError> {
    use std::net::IpAddr;
    use x509_parser::extensions::GeneralName;
    let (_, cert) = x509_parser::parse_x509_certificate(cert_der)
        .map_err(|e| SanError::Parse(format!("{e:?}")))?;
    let ext = cert
        .subject_alternative_name()
        .map_err(|e| SanError::Parse(format!("{e:?}")))?;
    let mut dns = Vec::new();
    let mut ips = Vec::new();
    let mut sans = Vec::new();
    if let Some(ext) = ext {
        for name in &ext.value.general_names {
            match name {
                GeneralName::DNSName(s) => {
                    sans.push((*s).to_string());
                    dns.push(s.to_lowercase());
                }
                GeneralName::IPAddress(b) => match bytes_to_ip(b) {
                    Some(ip) => {
                        sans.push(ip.to_string());
                        ips.push(ip);
                    }
                    None => sans.push(format!("invalid-ip({b:?})")),
                },
                other => sans.push(format!("{other:?}")),
            }
        }
    }
    for addr in addrs {
        let covered = match addr.parse::<IpAddr>() {
            Ok(ip) => ips.contains(&ip),
            Err(_) => dns.iter().any(|d| d == &addr.to_lowercase()),
        };
        if !covered {
            return Err(SanError::Uncovered {
                addr: addr.to_string(),
                sans,
            });
        }
    }
    Ok(())
}

/// Reject certificates outside their validity window now, with a clear
/// error instead of a mysterious handshake failure later.
fn check_validity(der: &[u8], which: &str) -> Result<(), LoadError> {
    let (_, cert) = x509_parser::parse_x509_certificate(der)
        .map_err(|e| LoadError::InvalidIdentity(format!("{which}: {e:?}")))?;
    let v = cert.validity();
    if v.is_valid() {
        return Ok(());
    }
    Err(LoadError::OutsideValidity {
        which: which.to_string(),
        not_before: v.not_before.to_string(),
        not_after: v.not_after.to_string(),
    })
}

/// Remaining lifetime of one certificate in whole days (negative = expired).
/// Monitoring hook for expiry alerting (security-v0.2 §2): poll
/// [`TlsConfig::expiry_status`] and alert below your rotation lead time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CertExpiry {
    /// `"ca"` or `"leaf"`.
    pub which: &'static str,
    pub not_after: String,
    pub days_left: i64,
}

impl TlsConfig {
    /// Parse CA and leaf validity windows and report remaining days.
    /// Parse failures surface as [`LoadError::InvalidIdentity`].
    pub fn expiry_status(&self) -> Result<Vec<CertExpiry>, LoadError> {
        [("ca", &self.ca_der), ("leaf", &self.cert_der)]
            .into_iter()
            .map(|(which, der)| {
                let (_, cert) = x509_parser::parse_x509_certificate(der)
                    .map_err(|e| LoadError::InvalidIdentity(format!("{which}: {e:?}")))?;
                let v = cert.validity();
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_secs() as i64)
                    .unwrap_or(0);
                Ok(CertExpiry {
                    which,
                    not_after: v.not_after.to_string(),
                    days_left: (v.not_after.timestamp() - now) / 86400,
                })
            })
            .collect()
    }
}

#[cfg(unix)]
fn check_key_permissions(path: &std::path::Path) -> Result<(), LoadError> {
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(path)
        .map_err(LoadError::Io)?
        .permissions()
        .mode();
    if mode & 0o077 != 0 {
        return Err(LoadError::KeyPermissions {
            path: path.display().to_string(),
            mode,
        });
    }
    Ok(())
}

/// Non-Unix platforms have no mode bits to check; deployment guidance
/// (security-v0.2 §2) still applies to the operator.
#[cfg(not(unix))]
fn check_key_permissions(_path: &std::path::Path) -> Result<(), LoadError> {
    Ok(())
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

    fn test_file(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "krapition-tls-{}-{}-{name}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ))
    }

    #[cfg(unix)]
    fn write_mode(path: &std::path::Path, bytes: &[u8], mode: u32) {
        use std::os::unix::fs::PermissionsExt;
        std::fs::write(path, bytes).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn load_from_files_roundtrips_with_owner_only_key() {
        let (ca_cert, ca_key) = generate_cluster_ca().unwrap();
        let (cert_der, key_der) = issue_node_cert(&ca_cert, &ca_key).unwrap();
        let ca_p = test_file("ca.der");
        let cert_p = test_file("cert.der");
        let key_p = test_file("key.der");
        write_mode(&ca_p, &ca_der(&ca_cert), 0o644);
        write_mode(&cert_p, &cert_der, 0o644);
        write_mode(&key_p, &key_der, 0o600);
        let cfg = TlsConfig::load_from_files(&ca_p, &cert_p, &key_p).unwrap();
        assert_eq!(cfg.cert_der, cert_der);
        assert_eq!(cfg.key_der, key_der);
        for p in [&ca_p, &cert_p, &key_p] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[cfg(unix)]
    #[test]
    fn load_from_files_rejects_group_readable_key() {
        let (ca_cert, ca_key) = generate_cluster_ca().unwrap();
        let (cert_der, key_der) = issue_node_cert(&ca_cert, &ca_key).unwrap();
        let ca_p = test_file("ca.der");
        let cert_p = test_file("cert.der");
        let key_p = test_file("key.der");
        write_mode(&ca_p, &ca_der(&ca_cert), 0o644);
        write_mode(&cert_p, &cert_der, 0o644);
        write_mode(&key_p, &key_der, 0o640);
        match TlsConfig::load_from_files(&ca_p, &cert_p, &key_p) {
            Err(LoadError::KeyPermissions { mode, .. }) => assert_ne!(mode & 0o077, 0),
            other => panic!("expected KeyPermissions, got {other:?}"),
        }
        for p in [&ca_p, &cert_p, &key_p] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn load_from_files_rejects_missing_and_corrupt_input() {
        let missing = test_file("nope.der");
        let _ = std::fs::remove_file(&missing);
        match TlsConfig::load_from_files(&missing, &missing, &missing) {
            Err(LoadError::Io(_)) => {}
            other => panic!("expected Io, got {other:?}"),
        }
        // Readable files, unusable bytes: fail fast as InvalidIdentity.
        let ca_p = test_file("ca.der");
        let cert_p = test_file("cert.der");
        let key_p = test_file("key.der");
        std::fs::write(&ca_p, b"not a cert").unwrap();
        std::fs::write(&cert_p, b"not a cert").unwrap();
        std::fs::write(&key_p, b"not a key").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&key_p, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        match TlsConfig::load_from_files(&ca_p, &cert_p, &key_p) {
            Err(LoadError::InvalidIdentity(_)) => {}
            other => panic!("expected InvalidIdentity, got {other:?}"),
        }
        for p in [&ca_p, &cert_p, &key_p] {
            let _ = std::fs::remove_file(p);
        }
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
            payload: krapition_protocol::HeartbeatPayload { known_peers: vec![], owned: vec![] },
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

    /// Mint a leaf with an explicit validity window. Not file-related,
    /// so this helper is available on all platforms.
    fn mint_leaf(
        not_before: time::OffsetDateTime,
        not_after: time::OffsetDateTime,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        use rcgen::{CertificateParams, ExtendedKeyUsagePurpose, KeyPair, SanType};
        use std::net::IpAddr;
        let (ca_cert, ca_key) = generate_cluster_ca().unwrap();
        let mut params = CertificateParams::new(vec!["localhost".to_string()]).unwrap();
        params.subject_alt_names.push(SanType::IpAddress(
            "127.0.0.1".parse::<IpAddr>().unwrap(),
        ));
        params.extended_key_usages = vec![
            ExtendedKeyUsagePurpose::ServerAuth,
            ExtendedKeyUsagePurpose::ClientAuth,
        ];
        params.not_before = not_before;
        params.not_after = not_after;
        let key = KeyPair::generate().unwrap();
        let leaf = params.signed_by(&key, &ca_cert, &ca_key).unwrap();
        (
            ca_der(&ca_cert),
            leaf.der().to_vec(),
            key.serialize_der(),
        )
    }

    #[cfg(unix)]
    fn write_identity(
        tag: &str,
        not_before: time::OffsetDateTime,
        not_after: time::OffsetDateTime,
    ) -> (
        std::path::PathBuf,
        std::path::PathBuf,
        std::path::PathBuf,
    ) {
        use std::os::unix::fs::PermissionsExt;
        let (ca, cert, key) = mint_leaf(not_before, not_after);
        let ca_p = test_file(&format!("{tag}-ca.der"));
        let cert_p = test_file(&format!("{tag}-cert.der"));
        let key_p = test_file(&format!("{tag}-key.der"));
        std::fs::write(&ca_p, ca).unwrap();
        std::fs::write(&cert_p, cert).unwrap();
        std::fs::write(&key_p, key).unwrap();
        std::fs::set_permissions(&key_p, std::fs::Permissions::from_mode(0o600)).unwrap();
        (ca_p, cert_p, key_p)
    }

    #[cfg(unix)]
    #[test]
    fn load_from_files_rejects_expired_leaf() {
        let now = time::OffsetDateTime::now_utc();
        let (ca_p, cert_p, key_p) = write_identity(
            "expired",
            now - time::Duration::days(2),
            now - time::Duration::days(1),
        );
        match TlsConfig::load_from_files(&ca_p, &cert_p, &key_p) {
            Err(LoadError::OutsideValidity { which, .. }) => assert_eq!(which, "leaf"),
            other => panic!("expected OutsideValidity, got {other:?}"),
        }
        for p in [&ca_p, &cert_p, &key_p] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[cfg(unix)]
    #[test]
    fn load_from_files_rejects_not_yet_valid_leaf() {
        let now = time::OffsetDateTime::now_utc();
        let (ca_p, cert_p, key_p) = write_identity(
            "future",
            now + time::Duration::days(1),
            now + time::Duration::days(2),
        );
        match TlsConfig::load_from_files(&ca_p, &cert_p, &key_p) {
            Err(LoadError::OutsideValidity { which, .. }) => assert_eq!(which, "leaf"),
            other => panic!("expected OutsideValidity, got {other:?}"),
        }
        for p in [&ca_p, &cert_p, &key_p] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[cfg(unix)]
    #[test]
    fn load_from_files_accepts_fresh_identity() {
        let now = time::OffsetDateTime::now_utc();
        let (ca_p, cert_p, key_p) = write_identity(
            "fresh",
            now - time::Duration::hours(1),
            now + time::Duration::days(30),
        );
        let cfg = TlsConfig::load_from_files(&ca_p, &cert_p, &key_p).unwrap();
        assert!(!cfg.cert_der.is_empty());
        for p in [&ca_p, &cert_p, &key_p] {
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn expiry_status_reports_remaining_days() {
        let now = time::OffsetDateTime::now_utc();
        let (ca_der, cert_der, key_der) = mint_leaf(
            now - time::Duration::hours(1),
            now + time::Duration::days(10),
        );
        let cfg = TlsConfig {
            ca_der,
            cert_der,
            key_der,
        };
        let st = cfg.expiry_status().unwrap();
        assert_eq!(st.len(), 2);
        let leaf = st.iter().find(|s| s.which == "leaf").unwrap();
        // 10-day window, truncated: robust to the seconds between mint and check.
        assert!((9..=10).contains(&leaf.days_left), "{leaf:?}");
        assert!(!leaf.not_after.is_empty());
    }

    #[test]
    fn expiry_status_flags_expired_leaf() {
        let now = time::OffsetDateTime::now_utc();
        let (ca_der, cert_der, key_der) = mint_leaf(
            now - time::Duration::days(2),
            now - time::Duration::days(1),
        );
        let cfg = TlsConfig {
            ca_der,
            cert_der,
            key_der,
        };
        let st = cfg.expiry_status().unwrap();
        let leaf = st.iter().find(|s| s.which == "leaf").unwrap();
        assert!(leaf.days_left < 0, "{leaf:?}");
        // The CA itself is fresh: only the leaf is negative.
        let ca = st.iter().find(|s| s.which == "ca").unwrap();
        assert!(ca.days_left > 0, "{ca:?}");
    }

    #[test]
    fn expiry_status_rejects_unparsable_bytes() {
        let cfg = TlsConfig {
            ca_der: b"not a cert".to_vec(),
            cert_der: vec![],
            key_der: vec![],
        };
        match cfg.expiry_status() {
            Err(LoadError::InvalidIdentity(_)) => {}
            other => panic!("expected InvalidIdentity, got {other:?}"),
        }
    }

    #[test]
    fn san_coverage_accepts_minted_sans() {
        let now = time::OffsetDateTime::now_utc();
        let (_, cert_der, _) = mint_leaf(
            now - time::Duration::hours(1),
            now + time::Duration::days(30),
        );
        // Exact SANs from issue path: localhost + 127.0.0.1.
        check_san_coverage(&cert_der, &["localhost", "127.0.0.1"]).unwrap();
        // DNS matching ignores case, like WebPKI.
        check_san_coverage(&cert_der, &["LOCALHOST"]).unwrap();
        // Empty list trivially passes.
        check_san_coverage(&cert_der, &[]).unwrap();
    }

    #[test]
    fn san_coverage_rejects_undialable_or_bare_identities() {
        let now = time::OffsetDateTime::now_utc();
        let (_, cert_der, _) = mint_leaf(
            now - time::Duration::hours(1),
            now + time::Duration::days(30),
        );
        match check_san_coverage(&cert_der, &["192.168.0.1"]) {
            Err(SanError::Uncovered { addr, sans }) => {
                assert_eq!(addr, "192.168.0.1");
                assert!(sans.iter().any(|s| s == "127.0.0.1"), "{sans:?}");
            }
            other => panic!("expected Uncovered, got {other:?}"),
        }
        // The test CA mints no SANs at all: nothing is covered.
        let (ca_cert, _) = generate_cluster_ca().unwrap();
        match check_san_coverage(&ca_der(&ca_cert), &["localhost"]) {
            Err(SanError::Uncovered { sans, .. }) => assert!(sans.is_empty()),
            other => panic!("expected Uncovered, got {other:?}"),
        }
        // Garbage bytes fail to parse, not as Uncovered.
        match check_san_coverage(b"not a cert", &["localhost"]) {
            Err(SanError::Parse(_)) => {}
            other => panic!("expected Parse, got {other:?}"),
        }
    }

    /// Measures the evaluated default (security-v0.2 §1): the stock configs
    /// produce full handshakes every time — no session resumption.
    /// rustls 0.23 defaults the server ticketer to NeverProducesTickets and
    /// max_tls13_tickets to 0, so reconnects always pay the full handshake.
    /// This test pins that behavior: if a dependency upgrade starts
    /// resuming, revisit the §1 decision explicitly.
    #[tokio::test]
    async fn handshakes_are_full_without_ticket_producer() {
        use rustls::HandshakeKind;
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
            let acceptor =
                tokio_rustls::TlsAcceptor::from(Arc::new(server_config(&server_cfg).unwrap()));
            for _ in 0..2 {
                let (stream, _) = listener.accept().await.unwrap();
                acceptor.accept(stream).await.unwrap();
            }
        });
        // One client connector for both dials, as Node reuses its TlsState:
        // a shared resumption store is the precondition for resuming.
        let connector =
            tokio_rustls::TlsConnector::from(Arc::new(client_config(&client_cfg).unwrap()));
        let mut kinds = Vec::new();
        for _ in 0..2 {
            let stream = TcpStream::connect(addr).await.unwrap();
            let tls = connector
                .connect(loopback_server_name(), stream)
                .await
                .unwrap();
            kinds.push(tls.get_ref().1.handshake_kind());
        }
        server.await.unwrap();
        assert_eq!(
            kinds,
            vec![Some(HandshakeKind::Full), Some(HandshakeKind::Full)]
        );
    }
}
