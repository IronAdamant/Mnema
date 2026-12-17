//! Shared domain types for `mnema` (clean-slate Schema v1, zero legacy namespaces).

use std::collections::BTreeMap;

use crate::velum::json::JsonValue;

pub const SCHEMA_VERSION: u32 = 1;
pub const VELUM_EXPECTED_STAMP: &str =
    "352250cb82fbb047a5ade911cf73ff6a960dd879fd8d386ddd45530fc0599aa8";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryType {
    Decision,
    Preference,
    Insight,
    Fact,
    Reference,
    Note,
    Procedure,
    Context,
    Event,
}

impl MemoryType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Decision => "decision",
            Self::Preference => "preference",
            Self::Insight => "insight",
            Self::Fact => "fact",
            Self::Reference => "reference",
            Self::Note => "note",
            Self::Procedure => "procedure",
            Self::Context => "context",
            Self::Event => "event",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "decision" => Some(Self::Decision),
            "preference" => Some(Self::Preference),
            "insight" => Some(Self::Insight),
            "fact" => Some(Self::Fact),
            "reference" => Some(Self::Reference),
            "note" => Some(Self::Note),
            "procedure" => Some(Self::Procedure),
            "context" => Some(Self::Context),
            "event" => Some(Self::Event),
            _ => None,
        }
    }

    /// Per-type exponential recency decay half-life tau (days).
    pub fn recency_tau_days(self) -> f64 {
        match self {
            Self::Decision | Self::Preference => 365.0,
            Self::Insight => 240.0,
            Self::Fact | Self::Reference => 180.0,
            Self::Note | Self::Procedure | Self::Context => 90.0,
            Self::Event => 30.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrustTier {
    External = 0,
    Derived = 1,
    Consolidated = 2,
    Observed = 3,
    Direct = 4,
}

impl TrustTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::External => "external",
            Self::Derived => "derived",
            Self::Consolidated => "consolidated",
            Self::Observed => "observed",
            Self::Direct => "direct",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "external" => Some(Self::External),
            "derived" => Some(Self::Derived),
            "consolidated" => Some(Self::Consolidated),
            "observed" => Some(Self::Observed),
            "direct" => Some(Self::Direct),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AuthorType {
    Human,
    Agent,
    System,
}

impl AuthorType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Human => "human",
            Self::Agent => "agent",
            Self::System => "system",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "human" => Some(Self::Human),
            "agent" => Some(Self::Agent),
            "system" => Some(Self::System),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SourceType {
    Manual,
    Session,
    Capture,
    Import,
    Tandem,
}

impl SourceType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::Session => "session",
            Self::Capture => "capture",
            Self::Import => "import",
            Self::Tandem => "tandem",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "manual" => Some(Self::Manual),
            "session" => Some(Self::Session),
            "capture" => Some(Self::Capture),
            "import" => Some(Self::Import),
            "tandem" => Some(Self::Tandem),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RecallStrategy {
    Vector,
    Fusion,
    Hybrid,
    Bm25,
}

impl RecallStrategy {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vector => "vector",
            Self::Fusion => "fusion",
            Self::Hybrid => "hybrid",
            Self::Bm25 => "bm25",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vector" => Some(Self::Vector),
            "fusion" => Some(Self::Fusion),
            "hybrid" => Some(Self::Hybrid),
            "bm25" => Some(Self::Bm25),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeType {
    Supersedes,
    Refines,
    Supports,
    Contradicts,
    RelatedTo,
    ReferencedBy,
    DerivedFrom,
    ReferencesDoc,
    ReferencesGraph,
}

impl EdgeType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Supersedes => "supersedes",
            Self::Refines => "refines",
            Self::Supports => "supports",
            Self::Contradicts => "contradicts",
            Self::RelatedTo => "related_to",
            Self::ReferencedBy => "referenced_by",
            Self::DerivedFrom => "derived_from",
            Self::ReferencesDoc => "references_doc",
            Self::ReferencesGraph => "references_graph",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "supersedes" => Some(Self::Supersedes),
            "refines" => Some(Self::Refines),
            "supports" => Some(Self::Supports),
            "contradicts" => Some(Self::Contradicts),
            "related_to" | "related" => Some(Self::RelatedTo),
            "referenced_by" => Some(Self::ReferencedBy),
            "derived_from" => Some(Self::DerivedFrom),
            "references_doc" => Some(Self::ReferencesDoc),
            "references_graph" => Some(Self::ReferencesGraph),
            _ => None,
        }
    }
}

/// Fail-closed write-safety switches (Patch 1-5: must be present in global config).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteSafety {
    pub auto_link: bool,
    pub dedup: bool,
    pub content_edges: bool,
    pub import_dedup_content: bool,
}

impl WriteSafety {
    pub const VERBATIM: Self = Self {
        auto_link: false,
        dedup: false,
        content_edges: false,
        import_dedup_content: false,
    };

    pub const CONVERSATIONAL: Self = Self {
        auto_link: true,
        dedup: true,
        content_edges: true,
        import_dedup_content: true,
    };
}

/// Fail-closed recall boost configuration (Patch 6: fixes upstream +0.20 vs 0.044 RRF scale bug).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RecallBoostConfig {
    pub salience: f64,
    pub recency: f64,
}

impl RecallBoostConfig {
    pub const VERBATIM: Self = Self {
        salience: 0.0,
        recency: 0.0,
    };
}

/// Native global-only `[write_policy]` replacing fragile bash+jq hooks.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WritePolicyConfig {
    pub allowed_rooms: Vec<String>,
    pub require_room: bool,
    pub require_author: bool,
    pub require_author_type: bool,
    pub require_source: bool,
    pub require_type: bool,
    pub required_tags: Vec<String>,
    pub require_links: bool,
    pub require_prior_recall_in_session: bool,
}

/// Native global-only `[admin_policy]` gating destructive MCP calls and backup freshness.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdminPolicyConfig {
    pub allow_mcp_dream_apply: bool,
    pub allow_mcp_bulk_delete: bool,
    pub allow_mcp_skill_approve: bool,
    pub backup_max_age_days: u64,
    pub prune_min_age_days: u64,
    pub capture_staging_room: String,
}

impl Default for AdminPolicyConfig {
    fn default() -> Self {
        Self {
            allow_mcp_dream_apply: false,
            allow_mcp_bulk_delete: false,
            allow_mcp_skill_approve: false,
            backup_max_age_days: 7,
            prune_min_age_days: 30,
            capture_staging_room: "capture:inbox".to_string(),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct LinkInput {
    pub target: String,
    pub edge_type: EdgeType,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryRecord {
    pub id: String,
    pub content: String,
    pub tags: Vec<String>,
    pub metadata: BTreeMap<String, String>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub access_count: u64,
    pub recall_count: u64,
    pub last_accessed_ms: i64,
    pub deprecated: bool,
    pub deprecate_reason: Option<String>,
    pub deprecated_at_ms: Option<i64>,
    pub valid_from_ms: i64,
    pub valid_until_ms: Option<i64>,
    pub caller_valid_until_set: bool,
    pub memory_type: MemoryType,
    pub importance: f64,
    pub pinned: bool,
    pub room: Option<String>,
    pub slug: Option<String>,
    pub source: Option<String>,
    pub source_type: SourceType,
    pub author: Option<String>,
    pub author_type: AuthorType,
    pub trust_tier: TrustTier,
    pub source_hash: String,
    pub external_ref: Option<String>,
    pub embedding: Option<Vec<f32>>,
}

impl MemoryRecord {
    pub fn to_json(&self) -> JsonValue {
        let mut meta = Vec::new();
        for (k, v) in &self.metadata {
            meta.push((k.clone(), JsonValue::Str(v.clone())));
        }
        JsonValue::object(vec![
            ("id", JsonValue::Str(self.id.clone())),
            ("content", JsonValue::Str(self.content.clone())),
            (
                "tags",
                JsonValue::Array(self.tags.iter().cloned().map(JsonValue::Str).collect()),
            ),
            ("metadata", JsonValue::Object(meta)),
            ("created_at_ms", JsonValue::Int(self.created_at_ms)),
            ("updated_at_ms", JsonValue::Int(self.updated_at_ms)),
            ("access_count", JsonValue::Int(self.access_count as i64)),
            ("recall_count", JsonValue::Int(self.recall_count as i64)),
            ("last_accessed_ms", JsonValue::Int(self.last_accessed_ms)),
            ("deprecated", JsonValue::Bool(self.deprecated)),
            (
                "deprecate_reason",
                match &self.deprecate_reason {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "deprecated_at_ms",
                match self.deprecated_at_ms {
                    Some(v) => JsonValue::Int(v),
                    None => JsonValue::Null,
                },
            ),
            ("valid_from_ms", JsonValue::Int(self.valid_from_ms)),
            (
                "valid_until_ms",
                match self.valid_until_ms {
                    Some(v) => JsonValue::Int(v),
                    None => JsonValue::Null,
                },
            ),
            (
                "caller_valid_until_set",
                JsonValue::Bool(self.caller_valid_until_set),
            ),
            (
                "memory_type",
                JsonValue::Str(self.memory_type.as_str().to_string()),
            ),
            ("importance", JsonValue::Float(self.importance)),
            ("pinned", JsonValue::Bool(self.pinned)),
            (
                "room",
                match &self.room {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "slug",
                match &self.slug {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "source",
                match &self.source {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "source_type",
                JsonValue::Str(self.source_type.as_str().to_string()),
            ),
            (
                "author",
                match &self.author {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "author_type",
                JsonValue::Str(self.author_type.as_str().to_string()),
            ),
            (
                "trust_tier",
                JsonValue::Str(self.trust_tier.as_str().to_string()),
            ),
            ("source_hash", JsonValue::Str(self.source_hash.clone())),
            (
                "external_ref",
                match &self.external_ref {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
        ])
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryEdge {
    pub id: String,
    pub source_id: String,
    pub target_id: String,
    pub edge_type: EdgeType,
    pub weight: f64,
    pub created_at_ms: i64,
    pub context: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryDocEdge {
    pub memory_id: String,
    pub doc_id: String,
    pub relation: String,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MemoryGraphEdge {
    pub memory_id: String,
    pub atlas_ref: String,
    pub relation: String,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TimelineEvent {
    pub seq: u64,
    pub ts_ms: i64,
    pub kind: String,
    pub target_id: String,
    pub actor: String,
    pub detail: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct RoomRecord {
    pub id: String,
    pub name: String,
    pub category: String,
    pub title: String,
    pub description: String,
    pub aliases: Vec<String>,
    pub summary_doc_id: Option<String>,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TombstoneRecord {
    pub hash: String,
    pub canonical_preview: String,
    pub reason: String,
    pub created_at_ms: i64,
    pub actor: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DocChunk {
    pub chunk_idx: usize,
    pub heading: String,
    pub text: String,
    pub embedding: Option<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct DocumentRecord {
    pub id: String,
    pub slug: String,
    pub path: String,
    pub title: String,
    pub content: String,
    pub content_type: String,
    pub tags: Vec<String>,
    pub room: Option<String>,
    pub depth: usize,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
    pub chunks: Vec<DocChunk>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SkillVersion {
    pub version: u32,
    pub status: String,
    pub is_current: bool,
    pub content: String,
    pub author: String,
    pub created_at_ms: i64,
    pub package_hash: String,
    pub lint_warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SkillRecord {
    pub id: String,
    pub name: String,
    pub description: String,
    pub package_hash: String,
    pub versions: Vec<SkillVersion>,
    pub usage_count: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct SkillLedgerEntry {
    pub seq: u64,
    pub ts_ms: i64,
    pub skill_id: String,
    pub version: u32,
    pub action: String,
    pub actor: String,
    pub package_hash: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ObservationRecord {
    pub id: String,
    pub session_id: String,
    pub role: String,
    pub content: String,
    pub content_hash: String,
    pub created_at_ms: i64,
    pub processed: bool,
    pub lease_until_ms: Option<i64>,
    pub batch_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct MaintenanceRun {
    pub run_id: String,
    pub started_at_ms: i64,
    pub completed_at_ms: Option<i64>,
    pub dry_run: bool,
    pub current_phase: u8,
    pub slices_completed: u32,
    pub notes: Vec<String>,
    pub pruned_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FederatedRef {
    pub id: String,
    pub source_store: String,
    pub project: String,
    pub canonical_ref: String,
    pub authoritative_tool: String,
    pub title: String,
    pub content: String,
    pub tags: Vec<String>,
    pub mtime_ns: u64,
    pub size: u64,
    pub sha256: String,
    pub embedding: Option<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StoreSnapshot {
    pub schema_version: u32,
    pub store_id: String,
    pub last_backup_at_ms: Option<i64>,
    pub next_seq: u64,
    pub memories: BTreeMap<String, MemoryRecord>,
    pub memory_edges: Vec<MemoryEdge>,
    pub memory_doc_edges: Vec<MemoryDocEdge>,
    pub memory_graph_edges: Vec<MemoryGraphEdge>,
    pub timeline: Vec<TimelineEvent>,
    pub rooms: BTreeMap<String, RoomRecord>,
    pub room_aliases: BTreeMap<String, String>,
    pub tombstones: BTreeMap<String, TombstoneRecord>,
    pub documents: BTreeMap<String, DocumentRecord>,
    pub skills: BTreeMap<String, SkillRecord>,
    pub skill_ledger: Vec<SkillLedgerEntry>,
    pub observations: BTreeMap<String, ObservationRecord>,
    pub maintenance_runs: Vec<MaintenanceRun>,
    pub federated_refs: BTreeMap<String, FederatedRef>,
}

impl Default for StoreSnapshot {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            store_id: crate::velum::crypto::uuid_v7(),
            last_backup_at_ms: None,
            next_seq: 1,
            memories: BTreeMap::new(),
            memory_edges: Vec::new(),
            memory_doc_edges: Vec::new(),
            memory_graph_edges: Vec::new(),
            timeline: Vec::new(),
            rooms: BTreeMap::new(),
            room_aliases: BTreeMap::new(),
            tombstones: BTreeMap::new(),
            documents: BTreeMap::new(),
            skills: BTreeMap::new(),
            skill_ledger: Vec::new(),
            observations: BTreeMap::new(),
            maintenance_runs: Vec::new(),
            federated_refs: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct RecallQuery {
    pub query: String,
    pub strategy: Option<RecallStrategy>,
    pub sources: Vec<String>,
    pub project: Option<String>,
    pub room: Option<String>,
    pub tags: Vec<String>,
    pub limit: usize,
    pub fuzzy: Option<bool>,
    pub strict: bool,
    pub strict_floor: f64,
    pub at_ms: Option<i64>,
    pub valid_at_ms: Option<i64>,
    pub diverse: bool,
    pub salience_override: Option<f64>,
    pub recency_override: Option<f64>,
    pub graph_rerank: bool,
    pub pack_budget: Option<usize>,
    pub exclude_ids: Vec<String>,
    pub explain: bool,
    pub enrich: bool,
    pub session_id: Option<String>,
}

impl Default for RecallQuery {
    fn default() -> Self {
        Self {
            query: String::new(),
            strategy: None,
            sources: vec!["memory".to_string()],
            project: None,
            room: None,
            tags: Vec::new(),
            limit: 10,
            fuzzy: None,
            strict: false,
            strict_floor: 0.50,
            at_ms: None,
            valid_at_ms: None,
            diverse: false,
            salience_override: None,
            recency_override: None,
            graph_rerank: false,
            pack_budget: None,
            exclude_ids: Vec::new(),
            explain: false,
            enrich: false,
            session_id: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RecallHit {
    pub id: String,
    pub content: String,
    pub score: f64,
    pub raw_vector_sim: f64,
    pub bm25_score: f64,
    pub fuzzy_score: f64,
    pub match_mode: String,
    pub source_store: String,
    pub project: Option<String>,
    pub canonical_ref: Option<String>,
    pub authoritative_tool: Option<String>,
    pub room: Option<String>,
    pub memory_type: Option<String>,
    pub created_at_ms: i64,
    pub deprecated: bool,
    pub explanation: Option<String>,
    pub enrichment: Option<String>,
}

impl RecallHit {
    pub fn to_json(&self) -> JsonValue {
        JsonValue::object(vec![
            ("id", JsonValue::Str(self.id.clone())),
            ("content", JsonValue::Str(self.content.clone())),
            ("score", JsonValue::Float(self.score)),
            ("raw_vector_sim", JsonValue::Float(self.raw_vector_sim)),
            ("bm25_score", JsonValue::Float(self.bm25_score)),
            ("fuzzy_score", JsonValue::Float(self.fuzzy_score)),
            ("match_mode", JsonValue::Str(self.match_mode.clone())),
            ("source_store", JsonValue::Str(self.source_store.clone())),
            (
                "project",
                match &self.project {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "canonical_ref",
                match &self.canonical_ref {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "authoritative_tool",
                match &self.authoritative_tool {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "room",
                match &self.room {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "memory_type",
                match &self.memory_type {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
            ("created_at_ms", JsonValue::Int(self.created_at_ms)),
            ("deprecated", JsonValue::Bool(self.deprecated)),
            (
                "explanation",
                match &self.explanation {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
            (
                "enrichment",
                match &self.enrichment {
                    Some(s) => JsonValue::Str(s.clone()),
                    None => JsonValue::Null,
                },
            ),
        ])
    }
}

pub fn now_ms() -> i64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}
