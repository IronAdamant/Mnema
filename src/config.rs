//! Fail-closed global + sanitized project configuration for `mnema`.
//!
//! Enforces Patches 1-6:
//! - Global `mnema.toml` MUST explicitly specify `[write]` (`auto_link`, `dedup`,
//!   `content_edges`), `[import]` (`dedup_content`), and `[recall_boost]` (`salience`,
//!   `recency`) or loading fails closed with [`ConfigError`].
//! - Optional project-local TOML is sanitized through
//!   [`crate::velum::toml::strip_untrusted_project_keys`] before deep-merging safe keys.

use std::error::Error;
use std::fmt;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::embedder_http::HttpEmbedderConfig;
use crate::synonyms::SynonymConfig;
use crate::types::{
    AdminPolicyConfig, RecallBoostConfig, RecallStrategy, WritePolicyConfig, WriteSafety,
};
use crate::velum::crypto::id_hex;
use crate::velum::privacy::PrivacyMode;
use crate::velum::toml::{
    deep_merge, get_path, parse as parse_toml, strip_untrusted_project_keys, TomlValue,
};

/// Fail-closed configuration error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError {
    pub message: String,
}

impl ConfigError {
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for ConfigError {}

/// Resolved runtime configuration for `mnema`.
#[derive(Debug, Clone, PartialEq)]
pub struct MnemaConfig {
    pub home_dir: PathBuf,
    pub default_strategy: RecallStrategy,
    pub write_safety: WriteSafety,
    pub recall_boost: RecallBoostConfig,
    pub write_policy: WritePolicyConfig,
    pub admin_policy: AdminPolicyConfig,
    pub privacy_mode: PrivacyMode,
    pub embedder_tier: String,
    pub model_path: Option<PathBuf>,
    pub ollama_url: Option<String>,
    pub ollama_model: Option<String>,
    pub http_embedder: HttpEmbedderConfig,
    pub synonyms: SynonymConfig,
    pub strict_floor: f64,
    pub hnsw_threshold: usize,
    pub server_bind: String,
    pub admin_token_sha256: Option<String>,
    pub readonly_token_sha256: Option<String>,
}

impl MnemaConfig {
    /// Verbatim fail-safe defaults (Patches 1-6: no hidden write mutations, zero recall boost).
    pub fn verbatim_default(home_dir: PathBuf) -> Self {
        Self {
            home_dir,
            default_strategy: RecallStrategy::Hybrid,
            write_safety: WriteSafety::VERBATIM,
            recall_boost: RecallBoostConfig::VERBATIM,
            write_policy: WritePolicyConfig::default(),
            admin_policy: AdminPolicyConfig::default(),
            privacy_mode: PrivacyMode::Redact,
            embedder_tier: "auto".to_string(),
            model_path: None,
            ollama_url: None,
            ollama_model: None,
            http_embedder: HttpEmbedderConfig::default(),
            synonyms: SynonymConfig::default(),
            strict_floor: 0.50,
            hnsw_threshold: 25_000,
            server_bind: "127.0.0.1:4190".to_string(),
            admin_token_sha256: None,
            readonly_token_sha256: None,
        }
    }

    /// Render a complete verbatim `mnema.toml` with explicit required sections.
    pub fn default_toml_string() -> String {
        [
            "# Mnema global configuration (verbatim fail-closed defaults).",
            "",
            "[recall]",
            "default_strategy = \"hybrid\"",
            "strict_floor = 0.50",
            "",
            "[write]",
            "auto_link = false",
            "dedup = false",
            "content_edges = false",
            "",
            "[import]",
            "dedup_content = false",
            "",
            "[recall_boost]",
            "salience = 0.0",
            "recency = 0.0",
            "",
            "[privacy]",
            "mode = \"redact\"",
            "",
            "[embedder]",
            "tier = \"auto\"",
            "",
            "[vector]",
            "hnsw_threshold = 25000",
            "",
            "[write_policy]",
            "allowed_rooms = []",
            "require_room = false",
            "require_author = false",
            "require_author_type = false",
            "require_source = false",
            "require_type = false",
            "required_tags = []",
            "require_links = false",
            "require_prior_recall_in_session = false",
            "",
            "[admin_policy]",
            "allow_mcp_dream_apply = false",
            "allow_mcp_bulk_delete = false",
            "allow_mcp_skill_approve = false",
            "backup_max_age_days = 7",
            "capture_staging_room = \"capture:inbox\"",
            "",
            "[server]",
            "bind = \"127.0.0.1:4190\"",
            "",
        ]
        .join("\n")
    }

    /// Parse global TOML strictly (fail-closed on missing `[write]`, `[import]`, or
    /// `[recall_boost]` keys) and optionally deep-merge sanitized project TOML.
    ///
    /// Returns `(MnemaConfig, stripped_project_keys)`.
    pub fn load_strict(
        global_toml: &str,
        project_toml: Option<&str>,
        home_dir: PathBuf,
    ) -> Result<(Self, Vec<String>), ConfigError> {
        let global_val = parse_toml(global_toml)
            .map_err(|e| ConfigError::new(format!("invalid global mnema.toml: {e}")))?;

        // Fail-closed validation on global-only safety sections (Patches 1-6).
        let write_safety = parse_required_write_safety(&global_val)?;
        let recall_boost = parse_required_recall_boost(&global_val)?;

        // Merge only sanitized safe keys from optional project-local TOML.
        let mut merged = global_val.clone();
        let mut stripped_keys = Vec::new();
        if let Some(pt) = project_toml {
            let mut proj_val = parse_toml(pt)
                .map_err(|e| ConfigError::new(format!("invalid project mnema.toml: {e}")))?;
            stripped_keys = strip_untrusted_project_keys(&mut proj_val);
            // Also guard against project-local embedder endpoint/model path overrides.
            strip_project_embedder_secrets(&mut proj_val, &mut stripped_keys);
            deep_merge(&mut merged, &proj_val);
        }

        let mut cfg = Self::verbatim_default(home_dir);
        cfg.write_safety = write_safety;
        cfg.recall_boost = recall_boost;

        // Safe recall/vector settings (may come from sanitized project overlay).
        if let Some(val) =
            get_path(&merged, "recall.default_strategy").or_else(|| merged.get("default_strategy"))
        {
            let s = val
                .as_str()
                .ok_or_else(|| ConfigError::new("recall.default_strategy must be a string"))?;
            cfg.default_strategy = RecallStrategy::parse(s).ok_or_else(|| {
                ConfigError::new(format!(
                    "invalid recall.default_strategy '{s}' (expected vector|fusion|hybrid|bm25)"
                ))
            })?;
        }

        if let Some(val) =
            get_path(&merged, "recall.strict_floor").or_else(|| merged.get("strict_floor"))
        {
            let f = val
                .as_f64()
                .ok_or_else(|| ConfigError::new("recall.strict_floor must be a number"))?;
            if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                return Err(ConfigError::new(
                    "recall.strict_floor must be finite and within [0.0, 1.0]",
                ));
            }
            cfg.strict_floor = f;
        }

        if let Some(val) = get_path(&merged, "vector.hnsw_threshold")
            .or_else(|| get_path(&merged, "index.hnsw_threshold"))
            .or_else(|| merged.get("hnsw_threshold"))
        {
            let n = val
                .as_i64()
                .ok_or_else(|| ConfigError::new("vector.hnsw_threshold must be an integer"))?;
            if n <= 0 {
                return Err(ConfigError::new("vector.hnsw_threshold must be positive"));
            }
            cfg.hnsw_threshold = n as usize;
        }

        // Global-only policy, privacy, server, auth, and embedder path/URL settings
        // are read strictly from `global_val` so project configs can never escalate privileges.
        cfg.write_policy = parse_write_policy(&global_val)?;
        cfg.admin_policy = parse_admin_policy(&global_val)?;
        cfg.privacy_mode = parse_privacy_mode(&global_val)?;

        if let Some(val) =
            get_path(&global_val, "embedder.tier").or_else(|| global_val.get("embedder_tier"))
        {
            let s = val
                .as_str()
                .ok_or_else(|| ConfigError::new("embedder.tier must be a string"))?;
            cfg.embedder_tier = s.trim().to_ascii_lowercase();
        }
        if let Some(val) =
            get_path(&global_val, "embedder.model_path").or_else(|| global_val.get("model_path"))
        {
            let s = val
                .as_str()
                .ok_or_else(|| ConfigError::new("embedder.model_path must be a string"))?;
            if !s.trim().is_empty() {
                cfg.model_path = Some(PathBuf::from(s));
            }
        }
        if let Some(val) =
            get_path(&global_val, "embedder.ollama_url").or_else(|| global_val.get("ollama_url"))
        {
            let s = val
                .as_str()
                .ok_or_else(|| ConfigError::new("embedder.ollama_url must be a string"))?;
            if !s.trim().is_empty() {
                cfg.ollama_url = Some(s.to_string());
            }
        }
        if let Some(val) = get_path(&global_val, "embedder.ollama_model")
            .or_else(|| global_val.get("ollama_model"))
        {
            let s = val
                .as_str()
                .ok_or_else(|| ConfigError::new("embedder.ollama_model must be a string"))?;
            if !s.trim().is_empty() {
                cfg.ollama_model = Some(s.to_string());
            }
        }
        cfg.http_embedder = parse_http_embedder(&global_val, &cfg.ollama_url, &cfg.ollama_model)?;
        cfg.synonyms = SynonymConfig::parse_from_toml(&merged).map_err(ConfigError::new)?;

        if let Some(val) =
            get_path(&global_val, "server.bind").or_else(|| global_val.get("server_bind"))
        {
            let s = val
                .as_str()
                .ok_or_else(|| ConfigError::new("server.bind must be a string"))?;
            if s.trim().is_empty() {
                return Err(ConfigError::new("server.bind must not be empty"));
            }
            cfg.server_bind = s.to_string();
        }

        if let Some(val) = get_path(&global_val, "auth.admin_token_sha256")
            .or_else(|| get_path(&global_val, "server.admin_token_sha256"))
            .or_else(|| global_val.get("admin_token_sha256"))
        {
            let s = val
                .as_str()
                .ok_or_else(|| ConfigError::new("auth.admin_token_sha256 must be a string"))?;
            if !s.trim().is_empty() {
                cfg.admin_token_sha256 = Some(s.trim().to_ascii_lowercase());
            }
        }

        if let Some(val) = get_path(&global_val, "auth.readonly_token_sha256")
            .or_else(|| get_path(&global_val, "server.readonly_token_sha256"))
            .or_else(|| global_val.get("readonly_token_sha256"))
        {
            let s = val
                .as_str()
                .ok_or_else(|| ConfigError::new("auth.readonly_token_sha256 must be a string"))?;
            if !s.trim().is_empty() {
                cfg.readonly_token_sha256 = Some(s.trim().to_ascii_lowercase());
            }
        }

        Ok((cfg, stripped_keys))
    }

    /// Load `mnema.toml` from `home_dir` strictly, or initialize a default verbatim
    /// `mnema.toml` (mode `0600` on Unix) if none exists yet.
    pub fn load_or_init_home(home_dir: &Path) -> Result<Self, ConfigError> {
        fs::create_dir_all(home_dir).map_err(|e| {
            ConfigError::new(format!(
                "failed to create mnema home directory '{}': {e}",
                home_dir.display()
            ))
        })?;

        let cfg_path = home_dir.join("mnema.toml");
        if cfg_path.exists() {
            let raw = fs::read_to_string(&cfg_path).map_err(|e| {
                ConfigError::new(format!("failed to read '{}': {e}", cfg_path.display()))
            })?;
            let (mut cfg, _) = Self::load_strict(&raw, None, home_dir.to_path_buf())?;
            let extra_syn = SynonymConfig::load_optional_file(home_dir);
            cfg.synonyms.merge_from(&extra_syn);
            return Ok(cfg);
        }

        let default_toml = Self::default_toml_string();
        let tmp_path = home_dir.join(format!("mnema.toml.{}.tmp", id_hex(8)));
        {
            let mut opts = fs::OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            let mut f = opts.open(&tmp_path).map_err(|e| {
                ConfigError::new(format!(
                    "failed to create temp config '{}': {e}",
                    tmp_path.display()
                ))
            })?;
            f.write_all(default_toml.as_bytes()).map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                ConfigError::new(format!("failed to write default mnema.toml: {e}"))
            })?;
            f.sync_all().map_err(|e| {
                let _ = fs::remove_file(&tmp_path);
                ConfigError::new(format!("failed to sync default mnema.toml: {e}"))
            })?;
        }
        fs::rename(&tmp_path, &cfg_path).map_err(|e| {
            let _ = fs::remove_file(&tmp_path);
            ConfigError::new(format!(
                "failed to install default config '{}': {e}",
                cfg_path.display()
            ))
        })?;

        let (cfg, _) = Self::load_strict(&default_toml, None, home_dir.to_path_buf())?;
        Ok(cfg)
    }

    /// Ensure `home_dir/mnema.toml` exists on disk, creating the directory and default
    /// verbatim config lazily if absent (no-op if `mnema.toml` already exists).
    pub fn ensure_home_config(home_dir: &Path) -> Result<(), ConfigError> {
        if home_dir.join("mnema.toml").is_file() {
            return Ok(());
        }
        Self::load_or_init_home(home_dir).map(|_| ())
    }

    /// Load `mnema.toml` from `home_dir` strictly read-only (never creating directories or
    /// writing `mnema.toml`), applying an optional sanitized project-local TOML overlay.
    pub fn load_home_readonly(
        home_dir: &Path,
        project_toml_path: Option<&Path>,
    ) -> Result<(Self, Vec<String>), ConfigError> {
        let global_path = home_dir.join("mnema.toml");
        let global_raw = if global_path.exists() {
            fs::read_to_string(&global_path).map_err(|e| {
                ConfigError::new(format!("failed to read '{}': {e}", global_path.display()))
            })?
        } else {
            Self::default_toml_string()
        };
        let project_raw = match project_toml_path {
            Some(p) if p.exists() => Some(fs::read_to_string(p).map_err(|e| {
                ConfigError::new(format!(
                    "failed to read project config '{}': {e}",
                    p.display()
                ))
            })?),
            _ => None,
        };
        let (mut cfg, stripped) =
            Self::load_strict(&global_raw, project_raw.as_deref(), home_dir.to_path_buf())?;
        let extra_syn = SynonymConfig::load_optional_file(home_dir);
        cfg.synonyms.merge_from(&extra_syn);
        Ok((cfg, stripped))
    }

    /// Load `mnema.toml` from `home_dir` (initializing if absent) and apply an optional
    /// project-local TOML file with untrusted keys stripped.
    pub fn load_home_with_project(
        home_dir: &Path,
        project_toml_path: Option<&Path>,
    ) -> Result<(Self, Vec<String>), ConfigError> {
        let _ = Self::load_or_init_home(home_dir)?;
        let global_path = home_dir.join("mnema.toml");
        let global_raw = fs::read_to_string(&global_path).map_err(|e| {
            ConfigError::new(format!("failed to read '{}': {e}", global_path.display()))
        })?;
        let project_raw = match project_toml_path {
            Some(p) if p.exists() => Some(fs::read_to_string(p).map_err(|e| {
                ConfigError::new(format!(
                    "failed to read project config '{}': {e}",
                    p.display()
                ))
            })?),
            _ => None,
        };
        let (mut cfg, stripped) =
            Self::load_strict(&global_raw, project_raw.as_deref(), home_dir.to_path_buf())?;
        let extra_syn = SynonymConfig::load_optional_file(home_dir);
        cfg.synonyms.merge_from(&extra_syn);
        Ok((cfg, stripped))
    }
}

fn parse_required_write_safety(root: &TomlValue) -> Result<WriteSafety, ConfigError> {
    let write_tbl = root
        .get("write")
        .filter(|v| v.as_table().is_some())
        .ok_or_else(|| {
            ConfigError::new(
                "missing required global [write] section (must specify auto_link, dedup, content_edges)",
            )
        })?;

    let auto_link = require_bool(write_tbl, "auto_link", "write")?;
    let dedup = require_bool(write_tbl, "dedup", "write")?;
    let content_edges = require_bool(write_tbl, "content_edges", "write")?;

    let import_tbl = root
        .get("import")
        .filter(|v| v.as_table().is_some())
        .ok_or_else(|| {
            ConfigError::new(
                "missing required global [import] section (must specify dedup_content)",
            )
        })?;
    let import_dedup_content = require_bool(import_tbl, "dedup_content", "import")?;

    Ok(WriteSafety {
        auto_link,
        dedup,
        content_edges,
        import_dedup_content,
    })
}

fn parse_required_recall_boost(root: &TomlValue) -> Result<RecallBoostConfig, ConfigError> {
    let tbl = root
        .get("recall_boost")
        .filter(|v| v.as_table().is_some())
        .ok_or_else(|| {
            ConfigError::new(
                "missing required global [recall_boost] section (must specify salience and recency)",
            )
        })?;

    let salience = require_nonneg_f64(tbl, "salience", "recall_boost")?;
    let recency = require_nonneg_f64(tbl, "recency", "recall_boost")?;

    Ok(RecallBoostConfig { salience, recency })
}

fn parse_write_policy(root: &TomlValue) -> Result<WritePolicyConfig, ConfigError> {
    let mut wp = WritePolicyConfig::default();
    let Some(tbl) = root.get("write_policy") else {
        return Ok(wp);
    };
    if tbl.as_table().is_none() {
        return Err(ConfigError::new("[write_policy] must be a TOML table"));
    }

    if let Some(v) = tbl.get("allowed_rooms") {
        wp.allowed_rooms = parse_string_array(v, "write_policy.allowed_rooms")?;
    }
    if let Some(v) = tbl.get("require_room") {
        wp.require_room = as_bool_err(v, "write_policy.require_room")?;
    }
    if let Some(v) = tbl.get("require_author") {
        wp.require_author = as_bool_err(v, "write_policy.require_author")?;
    }
    if let Some(v) = tbl.get("require_author_type") {
        wp.require_author_type = as_bool_err(v, "write_policy.require_author_type")?;
    }
    if let Some(v) = tbl.get("require_source") {
        wp.require_source = as_bool_err(v, "write_policy.require_source")?;
    }
    if let Some(v) = tbl.get("require_type") {
        wp.require_type = as_bool_err(v, "write_policy.require_type")?;
    }
    if let Some(v) = tbl.get("required_tags") {
        wp.required_tags = parse_string_array(v, "write_policy.required_tags")?;
    }
    if let Some(v) = tbl.get("require_links") {
        wp.require_links = as_bool_err(v, "write_policy.require_links")?;
    }
    if let Some(v) = tbl.get("require_prior_recall_in_session") {
        wp.require_prior_recall_in_session =
            as_bool_err(v, "write_policy.require_prior_recall_in_session")?;
    }

    Ok(wp)
}

fn parse_admin_policy(root: &TomlValue) -> Result<AdminPolicyConfig, ConfigError> {
    let mut ap = AdminPolicyConfig::default();
    let Some(tbl) = root.get("admin_policy") else {
        return Ok(ap);
    };
    if tbl.as_table().is_none() {
        return Err(ConfigError::new("[admin_policy] must be a TOML table"));
    }

    if let Some(v) = tbl.get("allow_mcp_dream_apply") {
        ap.allow_mcp_dream_apply = as_bool_err(v, "admin_policy.allow_mcp_dream_apply")?;
    }
    if let Some(v) = tbl.get("allow_mcp_bulk_delete") {
        ap.allow_mcp_bulk_delete = as_bool_err(v, "admin_policy.allow_mcp_bulk_delete")?;
    }
    if let Some(v) = tbl.get("allow_mcp_skill_approve") {
        ap.allow_mcp_skill_approve = as_bool_err(v, "admin_policy.allow_mcp_skill_approve")?;
    }
    if let Some(v) = tbl.get("backup_max_age_days") {
        let d = v.as_i64().ok_or_else(|| {
            ConfigError::new("admin_policy.backup_max_age_days must be an integer")
        })?;
        if d < 0 {
            return Err(ConfigError::new(
                "admin_policy.backup_max_age_days must be non-negative",
            ));
        }
        ap.backup_max_age_days = d as u64;
    }
    if let Some(v) = tbl.get("prune_min_age_days") {
        let d = v.as_i64().ok_or_else(|| {
            ConfigError::new("admin_policy.prune_min_age_days must be an integer")
        })?;
        if d < 0 {
            return Err(ConfigError::new(
                "admin_policy.prune_min_age_days must be non-negative",
            ));
        }
        ap.prune_min_age_days = d as u64;
    }
    if let Some(v) = tbl.get("capture_staging_room") {
        let s = v.as_str().ok_or_else(|| {
            ConfigError::new("admin_policy.capture_staging_room must be a string")
        })?;
        if s.trim().is_empty() {
            return Err(ConfigError::new(
                "admin_policy.capture_staging_room must not be empty",
            ));
        }
        ap.capture_staging_room = s.trim().to_string();
    }

    Ok(ap)
}

fn parse_privacy_mode(root: &TomlValue) -> Result<PrivacyMode, ConfigError> {
    let raw = get_path(root, "privacy.mode").or_else(|| root.get("privacy_mode"));
    let Some(val) = raw else {
        return Ok(PrivacyMode::Redact);
    };
    let s = val
        .as_str()
        .ok_or_else(|| ConfigError::new("privacy.mode must be a string"))?;
    match s.trim().to_ascii_lowercase().as_str() {
        "redact" => Ok(PrivacyMode::Redact),
        "strict" => Ok(PrivacyMode::Strict),
        "off" => Ok(PrivacyMode::Off),
        other => Err(ConfigError::new(format!(
            "invalid privacy.mode '{other}' (expected redact|strict|off)"
        ))),
    }
}

fn parse_http_embedder(
    global_val: &TomlValue,
    ollama_url: &Option<String>,
    ollama_model: &Option<String>,
) -> Result<HttpEmbedderConfig, ConfigError> {
    let mut cfg = HttpEmbedderConfig::default();
    if let Some(val) = get_path(global_val, "embedder.enabled") {
        cfg.enabled = as_bool_err(val, "embedder.enabled")?;
    }
    if let Some(val) = get_path(global_val, "embedder.endpoint_url")
        .or_else(|| get_path(global_val, "embedder.http_url"))
    {
        let s = val
            .as_str()
            .ok_or_else(|| ConfigError::new("embedder.endpoint_url must be a string"))?;
        if !s.trim().is_empty() {
            cfg.endpoint_url = Some(s.trim().to_string());
        }
    }
    if cfg.endpoint_url.is_none() {
        cfg.endpoint_url = ollama_url.clone();
    }
    if let Some(val) = get_path(global_val, "embedder.model") {
        let s = val
            .as_str()
            .ok_or_else(|| ConfigError::new("embedder.model must be a string"))?;
        if !s.trim().is_empty() {
            cfg.model = Some(s.trim().to_string());
        }
    }
    if cfg.model.is_none() {
        cfg.model = ollama_model.clone();
    }
    if let Some(val) = get_path(global_val, "embedder.dims") {
        let n = val
            .as_i64()
            .ok_or_else(|| ConfigError::new("embedder.dims must be an integer"))?;
        if n <= 0 || n > 16_384 {
            return Err(ConfigError::new("embedder.dims must be in 1..=16384"));
        }
        cfg.dims = n as usize;
    }
    if let Some(val) = get_path(global_val, "embedder.allowed_hosts") {
        cfg.allowed_hosts = parse_string_array(val, "embedder.allowed_hosts")?;
    }
    if let Some(val) = get_path(global_val, "embedder.api_key_env") {
        let s = val
            .as_str()
            .ok_or_else(|| ConfigError::new("embedder.api_key_env must be a string"))?;
        if !s.trim().is_empty() {
            cfg.api_key_env = Some(s.trim().to_string());
        }
    }
    if let Some(val) = get_path(global_val, "embedder.timeout_ms") {
        let n = val
            .as_i64()
            .ok_or_else(|| ConfigError::new("embedder.timeout_ms must be an integer"))?;
        if n <= 0 {
            return Err(ConfigError::new("embedder.timeout_ms must be positive"));
        }
        cfg.timeout_ms = n as u64;
    }
    Ok(cfg)
}

fn strip_project_embedder_secrets(proj: &mut TomlValue, stripped: &mut Vec<String>) {
    const EMB_BLOCKED: &[&str] = &[
        "model_path",
        "ollama_url",
        "ollama_model",
        "tier",
        "enabled",
        "endpoint_url",
        "http_url",
        "model",
        "dims",
        "allowed_hosts",
        "api_key_env",
        "timeout_ms",
    ];
    if let TomlValue::Table(entries) = proj {
        if let Some((_, TomlValue::Table(emb))) = entries.iter_mut().find(|(k, _)| k == "embedder")
        {
            let mut kept = Vec::with_capacity(emb.len());
            for (k, v) in emb.drain(..) {
                if EMB_BLOCKED.contains(&k.as_str()) {
                    stripped.push(format!("embedder.{k}"));
                } else {
                    kept.push((k, v));
                }
            }
            *emb = kept;
        }
        let mut kept_root = Vec::with_capacity(entries.len());
        for (k, v) in entries.drain(..) {
            if k == "model_path"
                || k == "ollama_url"
                || k == "ollama_model"
                || k == "embedder_tier"
                || k == "endpoint_url"
            {
                stripped.push(k);
            } else {
                kept_root.push((k, v));
            }
        }
        *entries = kept_root;
    }
}

fn require_bool(tbl: &TomlValue, key: &str, section: &str) -> Result<bool, ConfigError> {
    let val = tbl.get(key).ok_or_else(|| {
        ConfigError::new(format!(
            "missing required global config key [{section}].{key}"
        ))
    })?;
    as_bool_err(val, &format!("{section}.{key}"))
}

fn as_bool_err(val: &TomlValue, path: &str) -> Result<bool, ConfigError> {
    val.as_bool()
        .ok_or_else(|| ConfigError::new(format!("config key '{path}' must be a boolean")))
}

fn require_nonneg_f64(tbl: &TomlValue, key: &str, section: &str) -> Result<f64, ConfigError> {
    let val = tbl.get(key).ok_or_else(|| {
        ConfigError::new(format!(
            "missing required global config key [{section}].{key}"
        ))
    })?;
    let f = val.as_f64().ok_or_else(|| {
        ConfigError::new(format!("config key '{section}.{key}' must be a number"))
    })?;
    if !f.is_finite() || f < 0.0 {
        return Err(ConfigError::new(format!(
            "config key '{section}.{key}' must be finite and >= 0.0"
        )));
    }
    Ok(f)
}

fn parse_string_array(val: &TomlValue, path: &str) -> Result<Vec<String>, ConfigError> {
    let arr = val.as_array().ok_or_else(|| {
        ConfigError::new(format!("config key '{path}' must be an array of strings"))
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item.as_str().ok_or_else(|| {
            ConfigError::new(format!(
                "config key '{path}' must contain only string elements"
            ))
        })?;
        out.push(s.to_string());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_global_toml() -> &'static str {
        r#"
[recall]
default_strategy = "vector"
strict_floor = 0.55

[write]
auto_link = false
dedup = false
content_edges = false

[import]
dedup_content = false

[recall_boost]
salience = 0.0
recency = 0.0

[privacy]
mode = "strict"

[write_policy]
allowed_rooms = ["eng", "ops"]
require_room = true
require_links = true

[admin_policy]
allow_mcp_dream_apply = false
allow_mcp_bulk_delete = false
allow_mcp_skill_approve = true
backup_max_age_days = 14
capture_staging_room = "capture:staging"

[server]
bind = "127.0.0.1:4199"

[auth]
admin_token_sha256 = "abcd"
readonly_token_sha256 = "1234"
"#
    }

    #[test]
    fn load_strict_accepts_complete_global_and_sanitizes_project() {
        let project = r#"
[recall]
default_strategy = "hybrid"
strict_floor = 0.62

[write]
auto_link = true
dedup = true
content_edges = true

[import]
dedup_content = true

[recall_boost]
salience = 0.9
recency = 0.9

[admin_policy]
allow_mcp_dream_apply = true

[server]
bind = "0.0.0.0:9999"

[vector]
hnsw_threshold = 1024
"#;
        let (cfg, stripped) =
            MnemaConfig::load_strict(valid_global_toml(), Some(project), PathBuf::from("/tmp/m"))
                .unwrap();

        // Safe project keys merged.
        assert_eq!(cfg.default_strategy, RecallStrategy::Hybrid);
        assert!((cfg.strict_floor - 0.62).abs() < 1e-9);
        assert_eq!(cfg.hnsw_threshold, 1024);

        // Untrusted project keys stripped and global settings preserved.
        assert_eq!(cfg.write_safety, WriteSafety::VERBATIM);
        assert_eq!(cfg.recall_boost, RecallBoostConfig::VERBATIM);
        assert!(!cfg.admin_policy.allow_mcp_dream_apply);
        assert!(cfg.admin_policy.allow_mcp_skill_approve);
        assert_eq!(cfg.admin_policy.backup_max_age_days, 14);
        assert_eq!(cfg.admin_policy.capture_staging_room, "capture:staging");
        assert_eq!(cfg.server_bind, "127.0.0.1:4199");
        assert_eq!(cfg.privacy_mode, PrivacyMode::Strict);
        assert!(cfg.write_policy.require_room);
        assert!(cfg.write_policy.require_links);
        assert_eq!(cfg.write_policy.allowed_rooms, vec!["eng", "ops"]);
        assert!(stripped.contains(&"write".to_string()));
        assert!(stripped.contains(&"import".to_string()));
        assert!(stripped.contains(&"recall_boost".to_string()));
        assert!(stripped.contains(&"admin_policy".to_string()));
        assert!(stripped.contains(&"server".to_string()));
    }

    #[test]
    fn load_strict_fails_closed_when_required_sections_or_keys_missing() {
        let cases = [
            // Missing [write]
            "[import]\ndedup_content = false\n[recall_boost]\nsalience = 0.0\nrecency = 0.0\n",
            // Missing [write].content_edges
            "[write]\nauto_link = false\ndedup = false\n[import]\ndedup_content = false\n[recall_boost]\nsalience = 0.0\nrecency = 0.0\n",
            // Missing [import]
            "[write]\nauto_link = false\ndedup = false\ncontent_edges = false\n[recall_boost]\nsalience = 0.0\nrecency = 0.0\n",
            // Missing [recall_boost]
            "[write]\nauto_link = false\ndedup = false\ncontent_edges = false\n[import]\ndedup_content = false\n",
            // Missing [recall_boost].recency
            "[write]\nauto_link = false\ndedup = false\ncontent_edges = false\n[import]\ndedup_content = false\n[recall_boost]\nsalience = 0.0\n",
            // Negative salience
            "[write]\nauto_link = false\ndedup = false\ncontent_edges = false\n[import]\ndedup_content = false\n[recall_boost]\nsalience = -0.1\nrecency = 0.0\n",
        ];
        for (i, raw) in cases.iter().enumerate() {
            let res = MnemaConfig::load_strict(raw, None, PathBuf::from("/tmp/m"));
            assert!(res.is_err(), "case {i} must fail closed");
        }
    }

    #[test]
    fn load_or_init_home_creates_and_enforces_strict_on_reload() {
        let dir = std::env::temp_dir().join(format!("mnema-cfg-test-{}", id_hex(8)));
        let cfg = MnemaConfig::load_or_init_home(&dir).unwrap();
        assert_eq!(cfg.write_safety, WriteSafety::VERBATIM);
        assert_eq!(cfg.recall_boost, RecallBoostConfig::VERBATIM);
        assert_eq!(cfg.default_strategy, RecallStrategy::Hybrid);
        assert!(dir.join("mnema.toml").exists());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(dir.join("mnema.toml"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Corrupt mnema.toml by removing required [write] section -> must fail closed!
        fs::write(
            dir.join("mnema.toml"),
            "[recall]\ndefault_strategy = \"vector\"\n",
        )
        .unwrap();
        assert!(MnemaConfig::load_or_init_home(&dir).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
