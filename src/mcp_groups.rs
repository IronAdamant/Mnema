//! Suite-wide MCP tool groups for `mnema-mcp` (`MNEMA_TOOLS` and `MNEMA_DISABLE`).
//!
//! Every Mnema MCP tool belongs to exactly one group. `core` is always on and cannot be
//! disabled. The 4 legacy single-parameter wrapper tools (`mnema_search`, `mnema_room_recall`,
//! `mnema_room_search`, `mnema_room_memories`) are folded into `mnema_recall` and `mnema_list`
//! and live in the `aliases` group, which is off by default unless explicitly enabled in
//! `MNEMA_TOOLS`.
//!
//! An unknown group or tool name in `MNEMA_TOOLS` or `MNEMA_DISABLE` fails startup with a
//! single-line error and exit code 2.

use std::collections::BTreeSet;

/// Primary tool groups (39 tools) plus the off-by-default `aliases` group (4 tools).
pub const GROUPS: &[(&str, &[&str])] = &[
    (
        "core",
        &["recall", "recall_sync", "remember", "list", "get", "stats"],
    ),
    (
        "edit",
        &[
            "update",
            "forget",
            "supersede",
            "tombstone_manage",
            "tandem_sync",
        ],
    ),
    (
        "audit",
        &[
            "contradictions",
            "conflict_candidates",
            "session_audit",
            "provenance",
            "timeline",
        ],
    ),
    (
        "rooms",
        &[
            "room_create",
            "room_manage",
            "room_link",
            "room_summary",
            "room_consolidate",
            "tags",
        ],
    ),
    (
        "docs",
        &[
            "doc_upsert",
            "doc_get",
            "doc_list",
            "doc_search",
            "doc_similar",
            "doc_delete",
        ],
    ),
    (
        "skills",
        &[
            "skill_search",
            "skill_list",
            "skill_show",
            "skill_similar",
            "skill_propose",
        ],
    ),
    ("graph", &["link", "related", "graph_query", "graph_edge"]),
    ("maintenance", &["capture", "dream"]),
    (
        "aliases",
        &["search", "room_recall", "room_search", "room_memories"],
    ),
];

const CORE_GROUP: &str = "core";
const ALIASES_GROUP: &str = "aliases";

/// Resolved set of enabled MCP tool names (stored as suffixes without the `mnema_` prefix).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolSurface {
    enabled: BTreeSet<&'static str>,
    from_tools_env: bool,
    disabled_labels: Vec<(&'static str, String)>,
}

impl Default for ToolSurface {
    /// Default surface: all 38 primary tools on; the 4 folded `aliases` off.
    fn default() -> Self {
        let mut enabled = BTreeSet::new();
        for &(group, tools) in GROUPS {
            if group != ALIASES_GROUP {
                for &t in tools {
                    enabled.insert(t);
                }
            }
        }
        Self {
            enabled,
            from_tools_env: false,
            disabled_labels: Vec::new(),
        }
    }
}

impl ToolSurface {
    /// Read `MNEMA_TOOLS` and `MNEMA_DISABLE` from the process environment.
    /// Returns a single-line error on any unknown name or attempt to disable `core`.
    pub fn from_env() -> Result<Self, String> {
        let tools = std::env::var("MNEMA_TOOLS").ok();
        let disable = std::env::var("MNEMA_DISABLE").ok();
        let tools_opt = tools.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let disable_opt = disable.as_deref().map(str::trim).filter(|s| !s.is_empty());
        Self::parse(tools_opt, disable_opt)
    }

    /// Parse explicit `tools` (`MNEMA_TOOLS`) and `disable` (`MNEMA_DISABLE`) lists.
    pub fn parse(tools: Option<&str>, disable: Option<&str>) -> Result<Self, String> {
        let mut enabled: BTreeSet<&'static str> = BTreeSet::new();
        let mut from_tools_env = false;

        if let Some(raw) = tools {
            from_tools_env = true;
            // `core` is always on.
            for &t in tools_in_group(CORE_GROUP) {
                enabled.insert(t);
            }
            let items = split_names(raw);
            if items.is_empty() {
                return Err(format!(
                    "MNEMA_TOOLS: empty list; groups: {}",
                    group_names_csv()
                ));
            }
            for name in items {
                match resolve_name(&name, true) {
                    Some(Resolved::All) => {
                        for &(g, ts) in GROUPS {
                            if g != ALIASES_GROUP {
                                for &t in ts {
                                    enabled.insert(t);
                                }
                            }
                        }
                    }
                    Some(Resolved::Group(g)) => {
                        for &t in tools_in_group(g) {
                            enabled.insert(t);
                        }
                    }
                    Some(Resolved::Tool(t)) => {
                        enabled.insert(t);
                    }
                    None => {
                        return Err(format!(
                            "MNEMA_TOOLS: unknown group or tool \"{name}\"; groups: {}",
                            group_names_csv()
                        ));
                    }
                }
            }
        } else {
            for &(g, ts) in GROUPS {
                if g != ALIASES_GROUP {
                    for &t in ts {
                        enabled.insert(t);
                    }
                }
            }
        }

        let mut disabled_labels = Vec::new();
        if let Some(raw) = disable {
            let items = split_names(raw);
            if items.is_empty() {
                return Err(format!(
                    "MNEMA_DISABLE: empty list; groups: {}",
                    group_names_csv()
                ));
            }
            for name in items {
                let (targets, label) = match resolve_name(&name, false) {
                    Some(Resolved::Group(g)) => (tools_in_group(g).to_vec(), g.to_string()),
                    Some(Resolved::Tool(t)) => (vec![t], format!("mnema_{t}")),
                    Some(Resolved::All) | None => {
                        return Err(format!(
                            "MNEMA_DISABLE: unknown group or tool \"{name}\"; groups: {}",
                            group_names_csv()
                        ));
                    }
                };
                if targets.iter().any(|t| group_of(t) == CORE_GROUP) {
                    return Err(format!(
                        "MNEMA_DISABLE: group \"core\" is always on and cannot be disabled (\"{name}\"); groups: {}",
                        group_names_csv()
                    ));
                }
                for t in targets {
                    enabled.remove(t);
                    disabled_labels.retain(|(existing, _)| *existing != t);
                    disabled_labels.push((t, label.clone()));
                }
            }
        }

        Ok(Self {
            enabled,
            from_tools_env,
            disabled_labels,
        })
    }

    /// Returns `true` if `tool_name` (either `mnema_recall` or `recall`) is enabled.
    pub fn is_enabled(&self, tool_name: &str) -> bool {
        let suffix = tool_name.strip_prefix("mnema_").unwrap_or(tool_name);
        self.enabled.contains(suffix)
    }

    /// Returns a 1-line refusal reason when `tool_name` is a known tool that is currently off.
    pub fn refusal(&self, tool_name: &str) -> Option<String> {
        let suffix = tool_name.strip_prefix("mnema_").unwrap_or(tool_name);
        if self.enabled.contains(suffix) {
            return None;
        }
        let known = all_suffixes().find(|&s| s == suffix)?;
        let group = group_of(known);
        if let Some((_, label)) = self.disabled_labels.iter().find(|(t, _)| *t == known) {
            return Some(format!(
                "tool \"mnema_{known}\" is disabled (group \"{group}\") by MNEMA_DISABLE; remove \"{label}\" from it to enable"
            ));
        }
        if group == ALIASES_GROUP {
            let hint = match known {
                "search" => "use mnema_recall with strategy=\"bm25\"",
                "room_recall" => "use mnema_recall with room=\"...\"",
                "room_search" => "use mnema_recall with strategy=\"bm25\" and room=\"...\"",
                "room_memories" => "use mnema_list with room=\"...\"",
                _ => "use mnema_recall or mnema_list",
            };
            return Some(format!(
                "tool \"mnema_{known}\" is an alias (group \"aliases\", off by default); {hint}, or add \"aliases\" to MNEMA_TOOLS"
            ));
        }
        if self.from_tools_env {
            return Some(format!(
                "tool \"mnema_{known}\" is disabled (group \"{group}\") by MNEMA_TOOLS; add \"{group}\" to it to enable"
            ));
        }
        Some(format!(
            "tool \"mnema_{known}\" is disabled (group \"{group}\")"
        ))
    }

    /// Returns the number of enabled tools.
    pub fn enabled_count(&self) -> usize {
        self.enabled.len()
    }
}

enum Resolved {
    All,
    Group(&'static str),
    Tool(&'static str),
}

fn split_names(raw: &str) -> Vec<String> {
    raw.split(|c: char| c == ',' || c.is_whitespace())
        .map(str::to_ascii_lowercase)
        .filter(|s| !s.is_empty())
        .collect()
}

fn all_suffixes() -> impl Iterator<Item = &'static str> {
    GROUPS.iter().flat_map(|(_, ts)| ts.iter().copied())
}

fn tools_in_group(group: &str) -> &'static [&'static str] {
    GROUPS
        .iter()
        .find(|(g, _)| *g == group)
        .map(|(_, ts)| *ts)
        .unwrap_or(&[])
}

pub fn group_of(suffix: &str) -> &'static str {
    let bare = suffix.strip_prefix("mnema_").unwrap_or(suffix);
    GROUPS
        .iter()
        .find(|(_, ts)| ts.contains(&bare))
        .map(|(g, _)| *g)
        .unwrap_or(CORE_GROUP)
}

fn resolve_name(name: &str, allow_all: bool) -> Option<Resolved> {
    if allow_all && name == "all" {
        return Some(Resolved::All);
    }
    if let Some(&(g, _)) = GROUPS.iter().find(|&&(g, _)| g == name) {
        return Some(Resolved::Group(g));
    }
    let suffix = name.strip_prefix("mnema_").unwrap_or(name);
    all_suffixes().find(|&t| t == suffix).map(Resolved::Tool)
}

pub fn group_names_csv() -> String {
    GROUPS
        .iter()
        .map(|(g, _)| *g)
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_surface_has_39_primary_tools_and_aliases_off() {
        let s = ToolSurface::default();
        assert_eq!(s.enabled_count(), 39);
        assert!(s.is_enabled("mnema_recall"));
        assert!(s.is_enabled("mnema_recall_sync"));
        assert!(s.is_enabled("mnema_list"));
        assert!(!s.is_enabled("mnema_search"));
        assert!(!s.is_enabled("mnema_room_recall"));
        assert!(!s.is_enabled("mnema_room_search"));
        assert!(!s.is_enabled("mnema_room_memories"));
        let refusal = s.refusal("mnema_search").unwrap();
        assert!(refusal.contains("mnema_recall"));
        assert!(refusal.contains("aliases"));
    }

    #[test]
    fn tools_and_disable_env_filtering_and_errors() {
        // Core only
        let s = ToolSurface::parse(Some("core"), None).unwrap();
        assert_eq!(s.enabled_count(), 6);
        assert!(s.is_enabled("mnema_recall"));
        assert!(s.is_enabled("mnema_recall_sync"));
        assert!(!s.is_enabled("mnema_dream"));

        // Opt-in aliases
        let s = ToolSurface::parse(Some("all,aliases"), None).unwrap();
        assert_eq!(s.enabled_count(), 43);
        assert!(s.is_enabled("mnema_search"));
        assert!(s.is_enabled("mnema_room_recall"));

        // Disable group & single tool
        let s = ToolSurface::parse(None, Some("docs, skills, mnema_dream")).unwrap();
        assert!(!s.is_enabled("mnema_doc_upsert"));
        assert!(!s.is_enabled("mnema_skill_list"));
        assert!(!s.is_enabled("mnema_dream"));
        assert!(s.is_enabled("mnema_capture"));
        assert!(s.is_enabled("mnema_recall"));

        // Unknown name fails with single-line error
        let err = ToolSurface::parse(Some("bogus_group"), None).unwrap_err();
        assert!(err.contains("MNEMA_TOOLS"));
        assert!(err.contains("bogus_group"));
        assert!(!err.contains('\n'));

        let err = ToolSurface::parse(None, Some("unknown_tool")).unwrap_err();
        assert!(err.contains("MNEMA_DISABLE"));
        assert!(err.contains("unknown_tool"));

        // Core cannot be disabled
        let err = ToolSurface::parse(None, Some("core")).unwrap_err();
        assert!(err.contains("core"));
        let err = ToolSurface::parse(None, Some("mnema_recall")).unwrap_err();
        assert!(err.contains("core"));
    }
}
