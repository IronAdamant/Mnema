//! Pure-`std` crash-safe ACID WAL + atomic compacted snapshot + advisory lockfile store.
//!
//! File layout inside `home_dir`:
//! - `state.snap`: magic `b"MNEM"`, version `u32` LE, payload len `u32` LE, UTF-8 JSON snapshot
//!   (with `_lsn`), CRC32C footer `u32` LE. Written atomically via `.tmp` + `sync_all` + `rename`.
//! - `state.wal`: sequence of length-prefixed CRC32C frames
//!   `[b"MWAL"][len: u32 LE][utf8 json payload][crc32c: u32 LE]`, `sync_data` on every commit.
//!   Automatically compacts every 256 frames or 4 MiB. Truncated/torn trailing frames recover
//!   cleanly on `open` without losing committed frames.
//! - `store.lock`: atomic `create_new` advisory lockfile with stale PID detection and
//!   zero-window atomic `rename` handoff. Strictly untouched by `open_readonly`.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::types::{
    now_ms, AuthorType, DocChunk, DocumentRecord, EdgeType, FederatedRef, MaintenanceRun,
    MemoryDocEdge, MemoryEdge, MemoryGraphEdge, MemoryRecord, MemoryType, ObservationRecord,
    RoomRecord, SkillLedgerEntry, SkillRecord, SkillVersion, SourceType, StoreSnapshot,
    TimelineEvent, TombstoneRecord, TrustTier, SCHEMA_VERSION,
};
use crate::velum::crypto::{crc32c, id_hex, sha256_hex};
use crate::velum::json::JsonValue;
use crate::velum::unicode::tombstone_canonical;

const SNAP_MAGIC: &[u8; 4] = b"MNEM";
const SNAP_VERSION: u32 = 1;
const WAL_MAGIC: &[u8; 4] = b"MWAL";
const COMPACT_WAL_FRAMES: usize = 256;
const COMPACT_WAL_BYTES: u64 = 4 * 1024 * 1024;

struct LockGuard {
    path: PathBuf,
    owner_token: String,
    #[cfg(windows)]
    _file: Option<File>,
}

impl Drop for LockGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            let _ = self._file.take();
        }
        if let Ok(cur) = fs::read_to_string(&self.path) {
            if cur == self.owner_token {
                let _ = fs::remove_file(&self.path);
            }
        }
    }
}

/// RAII guard for a per-operation write lock acquired via [`MnemaStore::lock_for_write`].
pub struct WriteLockToken(#[allow(dead_code)] LockGuard);

#[cfg(unix)]
fn file_stamp(path: &Path) -> (u64, u128, u64) {
    use std::os::unix::fs::MetadataExt;
    match fs::metadata(path) {
        Ok(m) => {
            let ns = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            (m.len(), ns, m.ino())
        }
        Err(_) => (0, 0, 0),
    }
}

#[cfg(not(unix))]
fn file_stamp(path: &Path) -> (u64, u128, u64) {
    match fs::metadata(path) {
        Ok(m) => {
            let ns = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            (m.len(), ns, 0)
        }
        Err(_) => (0, 0, 0),
    }
}

type DiskStamp = ((u64, u128, u64), (u64, u128, u64));

fn dir_disk_stamp(home_dir: &Path) -> DiskStamp {
    (
        file_stamp(&home_dir.join("state.snap")),
        file_stamp(&home_dir.join("state.wal")),
    )
}

/// Crash-safe ACID store wrapping an in-memory [`StoreSnapshot`].
pub struct MnemaStore {
    pub home_dir: PathBuf,
    pub snapshot: StoreSnapshot,
    pub readonly: bool,
    committed: StoreSnapshot,
    last_lsn: u64,
    wal_frames: usize,
    wal_bytes: u64,
    disk_stamp: DiskStamp,
    _lock: Option<LockGuard>,
}

impl MnemaStore {
    /// Open (or create) a read-write `MnemaStore` in `home_dir`, acquiring `store.lock`,
    /// loading `state.snap`, and replaying/recovering `state.wal`.
    pub fn open(home_dir: &Path) -> Result<Self, String> {
        Self::open_with_role(home_dir, "mnema")
    }

    /// Open (or create) a read-write `MnemaStore` in `home_dir`, tagging `store.lock` with
    /// `role` (e.g. `"mnema-serve"`) so contending callers see which process holds the lock.
    pub fn open_with_role(home_dir: &Path, role: &str) -> Result<Self, String> {
        fs::create_dir_all(home_dir)
            .map_err(|e| format!("failed to create store dir '{}': {e}", home_dir.display()))?;

        let lock = acquire_lock_for_open(home_dir, role)?;

        let snap_path = home_dir.join("state.snap");
        let wal_path = home_dir.join("state.wal");

        let (mut snapshot, snap_lsn) = load_snapshot_file(&snap_path)?.unwrap_or_default();

        let (wal_frames, wal_bytes, last_lsn, corrupt_reason) =
            replay_wal_file(&wal_path, &mut snapshot, snap_lsn, true)?;
        if let Some(reason) = corrupt_reason {
            return Err(reason);
        }
        let committed = snapshot.clone();
        let disk_stamp = dir_disk_stamp(home_dir);

        Ok(Self {
            home_dir: home_dir.to_path_buf(),
            snapshot,
            readonly: false,
            committed,
            last_lsn,
            wal_frames,
            wal_bytes,
            disk_stamp,
            _lock: Some(lock),
        })
    }

    /// Open a read-write `MnemaStore` WITHOUT holding a process-lifetime `store.lock`.
    ///
    /// Designed for long-lived multi-session servers (`mnema-mcp`) that acquire
    /// `store.lock` strictly per write operation via [`Self::lock_for_write`] and
    /// refresh reads via [`Self::refresh_if_changed`]. Never creates directories or
    /// `store.lock` on startup.
    pub fn open_unlocked(home_dir: &Path) -> Result<Self, String> {
        let snap_path = home_dir.join("state.snap");
        let wal_path = home_dir.join("state.wal");

        let (mut snapshot, snap_lsn) = load_snapshot_file(&snap_path)?.unwrap_or_default();

        let (wal_frames, wal_bytes, last_lsn, corrupt_reason) =
            replay_wal_file(&wal_path, &mut snapshot, snap_lsn, false)?;
        if let Some(reason) = corrupt_reason {
            return Err(reason);
        }
        let committed = snapshot.clone();
        let disk_stamp = dir_disk_stamp(home_dir);

        Ok(Self {
            home_dir: home_dir.to_path_buf(),
            snapshot,
            readonly: false,
            committed,
            last_lsn,
            wal_frames,
            wal_bytes,
            disk_stamp,
            _lock: None,
        })
    }

    /// Strictly read-only opener: NEVER creates directories, NEVER touches `store.lock`,
    /// NEVER truncates `state.wal`, and NEVER writes any byte to disk.
    pub fn open_readonly(home_dir: &Path) -> Result<Self, String> {
        let snap_path = home_dir.join("state.snap");
        let wal_path = home_dir.join("state.wal");

        let (mut snapshot, snap_lsn) = load_snapshot_file(&snap_path)?.unwrap_or_default();

        let (wal_frames, wal_bytes, last_lsn, corrupt_reason) =
            replay_wal_file(&wal_path, &mut snapshot, snap_lsn, false)?;
        if let Some(reason) = corrupt_reason {
            return Err(reason);
        }
        let committed = snapshot.clone();
        let disk_stamp = dir_disk_stamp(home_dir);

        Ok(Self {
            home_dir: home_dir.to_path_buf(),
            snapshot,
            readonly: true,
            committed,
            last_lsn,
            wal_frames,
            wal_bytes,
            disk_stamp,
            _lock: None,
        })
    }

    /// Reload snapshot + WAL from disk if `state.snap` or `state.wal` changed since
    /// the last load/commit. Returns `Ok(true)` when state was reloaded.
    pub fn refresh_if_changed(&mut self) -> Result<bool, String> {
        let cur = dir_disk_stamp(&self.home_dir);
        if cur == self.disk_stamp {
            return Ok(false);
        }
        self.reload_internal(false)?;
        Ok(true)
    }

    /// Acquire `store.lock` for one write operation with bounded backoff up to `wait`,
    /// then reload any external commits from disk before returning the RAII token.
    pub fn lock_for_write(
        &mut self,
        wait: std::time::Duration,
    ) -> Result<(WriteLockToken, bool), String> {
        if self.readonly {
            return Err("cannot lock_for_write: store opened read-only".to_string());
        }
        fs::create_dir_all(&self.home_dir).map_err(|e| {
            format!(
                "failed to create store dir '{}': {e}",
                self.home_dir.display()
            )
        })?;
        let guard = acquire_lock_with_retry(&self.home_dir, wait)?;
        let cur = dir_disk_stamp(&self.home_dir);
        let needs_wal_trunc = cur.1 .0 > self.wal_bytes;
        let reloaded = if cur != self.disk_stamp || needs_wal_trunc {
            self.reload_internal(true)?;
            true
        } else {
            false
        };
        Ok((WriteLockToken(guard), reloaded))
    }

    fn reload_internal(&mut self, recover_torn: bool) -> Result<(), String> {
        let snap_path = self.home_dir.join("state.snap");
        let wal_path = self.home_dir.join("state.wal");
        for attempt in 0..4 {
            let snap_before = file_stamp(&snap_path);
            let (mut snapshot, snap_lsn) = load_snapshot_file(&snap_path)?.unwrap_or_default();
            let (wal_frames, wal_bytes, last_lsn, corrupt_reason) =
                replay_wal_file(&wal_path, &mut snapshot, snap_lsn, recover_torn)?;
            if let Some(reason) = corrupt_reason {
                return Err(reason);
            }
            let snap_after = file_stamp(&snap_path);
            if snap_after != snap_before && attempt < 3 {
                continue;
            }
            let committed = snapshot.clone();
            self.snapshot = snapshot;
            self.committed = committed;
            self.last_lsn = last_lsn;
            self.wal_frames = wal_frames;
            self.wal_bytes = wal_bytes;
            self.disk_stamp = dir_disk_stamp(&self.home_dir);
            return Ok(());
        }
        unreachable!()
    }

    /// Append a durable CRC32C WAL frame capturing `(op, payload)` plus a compact lossless
    /// delta of any mutations applied to `self.snapshot` since the previous commit.
    /// Automatically compacts to `state.snap` every 256 WAL frames or 4 MiB.
    pub fn commit_frame(&mut self, op: &str, payload: &JsonValue) -> Result<(), String> {
        if self.readonly {
            return Err("cannot commit_frame: store opened read-only".to_string());
        }

        let next_lsn = self.last_lsn.saturating_add(1);
        let delta = compute_delta_json(&self.committed, &self.snapshot);
        let frame_obj = JsonValue::object(vec![
            ("lsn", JsonValue::Int(next_lsn as i64)),
            ("ts_ms", JsonValue::Int(now_ms())),
            ("op", JsonValue::Str(op.to_string())),
            ("payload", payload.clone()),
            ("delta", delta),
        ]);
        let json_bytes = frame_obj.to_json_string().into_bytes();
        let encoded = encode_wal_frame(&json_bytes)?;

        let wal_path = self.home_dir.join("state.wal");
        let mut file = open_wal_append(&wal_path)?;
        file.write_all(&encoded)
            .map_err(|e| format!("failed to write WAL frame: {e}"))?;
        file.sync_data()
            .map_err(|e| format!("failed to sync WAL frame: {e}"))?;

        self.last_lsn = next_lsn;
        self.wal_frames += 1;
        self.wal_bytes = self.wal_bytes.saturating_add(encoded.len() as u64);
        sync_committed_snapshot(&mut self.committed, &self.snapshot);
        self.disk_stamp = dir_disk_stamp(&self.home_dir);

        if self.wal_frames >= COMPACT_WAL_FRAMES || self.wal_bytes >= COMPACT_WAL_BYTES {
            self.compact()?;
        }

        Ok(())
    }

    /// Atomically write `state.snap` (`b"MNEM"`, version, CRC32C footer) via `.tmp` + `sync_all`
    /// + `fs::rename`, then atomically reset `state.wal`.
    pub fn compact(&mut self) -> Result<(), String> {
        if self.readonly {
            return Err("cannot compact: store opened read-only".to_string());
        }

        let snap_bytes = encode_snapshot_bytes(&self.snapshot, self.last_lsn)?;
        let snap_path = self.home_dir.join("state.snap");
        atomic_write_file(&self.home_dir, &snap_path, &snap_bytes)?;

        // Atomically replace state.wal with an empty file after state.snap is durable.
        let wal_path = self.home_dir.join("state.wal");
        atomic_write_file(&self.home_dir, &wal_path, &[])?;

        self.wal_frames = 0;
        self.wal_bytes = 0;
        self.committed = self.snapshot.clone();
        self.disk_stamp = dir_disk_stamp(&self.home_dir);
        Ok(())
    }

    /// Export the entire store snapshot as deterministic newline-delimited JSON (NDJSON).
    pub fn export_ndjson(&self) -> String {
        let mut lines = Vec::new();
        let meta = JsonValue::object(vec![
            ("record_type", JsonValue::Str("meta".to_string())),
            (
                "schema_version",
                JsonValue::Int(self.snapshot.schema_version as i64),
            ),
            ("store_id", JsonValue::Str(self.snapshot.store_id.clone())),
            (
                "last_backup_at_ms",
                opt_i64_json(self.snapshot.last_backup_at_ms),
            ),
            ("next_seq", JsonValue::Int(self.snapshot.next_seq as i64)),
        ]);
        lines.push(meta.to_json_string());

        for mem in self.snapshot.memories.values() {
            let mut obj = memory_to_json_full(mem);
            obj.set_key("record_type", JsonValue::Str("memory".to_string()));
            lines.push(obj.to_json_string());
        }
        for edge in &self.snapshot.memory_edges {
            let mut obj = memory_edge_to_json(edge);
            obj.set_key("record_type", JsonValue::Str("memory_edge".to_string()));
            lines.push(obj.to_json_string());
        }
        for edge in &self.snapshot.memory_doc_edges {
            let mut obj = memory_doc_edge_to_json(edge);
            obj.set_key("record_type", JsonValue::Str("memory_doc_edge".to_string()));
            lines.push(obj.to_json_string());
        }
        for edge in &self.snapshot.memory_graph_edges {
            let mut obj = memory_graph_edge_to_json(edge);
            obj.set_key(
                "record_type",
                JsonValue::Str("memory_graph_edge".to_string()),
            );
            lines.push(obj.to_json_string());
        }
        for ev in &self.snapshot.timeline {
            let mut obj = timeline_event_to_json(ev);
            obj.set_key("record_type", JsonValue::Str("timeline".to_string()));
            lines.push(obj.to_json_string());
        }
        for room in self.snapshot.rooms.values() {
            let mut obj = room_to_json(room);
            obj.set_key("record_type", JsonValue::Str("room".to_string()));
            lines.push(obj.to_json_string());
        }
        for (alias, target) in &self.snapshot.room_aliases {
            let obj = JsonValue::object(vec![
                ("record_type", JsonValue::Str("room_alias".to_string())),
                ("alias", JsonValue::Str(alias.clone())),
                ("target", JsonValue::Str(target.clone())),
            ]);
            lines.push(obj.to_json_string());
        }
        for tomb in self.snapshot.tombstones.values() {
            let mut obj = tombstone_to_json(tomb);
            obj.set_key("record_type", JsonValue::Str("tombstone".to_string()));
            lines.push(obj.to_json_string());
        }
        for doc in self.snapshot.documents.values() {
            let mut obj = document_to_json(doc);
            obj.set_key("record_type", JsonValue::Str("document".to_string()));
            lines.push(obj.to_json_string());
        }
        for skill in self.snapshot.skills.values() {
            let mut obj = skill_to_json(skill);
            obj.set_key("record_type", JsonValue::Str("skill".to_string()));
            lines.push(obj.to_json_string());
        }
        for entry in &self.snapshot.skill_ledger {
            let mut obj = skill_ledger_to_json(entry);
            obj.set_key("record_type", JsonValue::Str("skill_ledger".to_string()));
            lines.push(obj.to_json_string());
        }
        for obs in self.snapshot.observations.values() {
            let mut obj = observation_to_json(obs);
            obj.set_key("record_type", JsonValue::Str("observation".to_string()));
            lines.push(obj.to_json_string());
        }
        for run in &self.snapshot.maintenance_runs {
            let mut obj = maintenance_run_to_json(run);
            obj.set_key("record_type", JsonValue::Str("maintenance_run".to_string()));
            lines.push(obj.to_json_string());
        }
        for fref in self.snapshot.federated_refs.values() {
            let mut obj = federated_ref_to_json(fref);
            obj.set_key("record_type", JsonValue::Str("federated_ref".to_string()));
            lines.push(obj.to_json_string());
        }

        if lines.is_empty() {
            String::new()
        } else {
            let mut out = lines.join("\n");
            out.push('\n');
            out
        }
    }

    /// Import records from NDJSON into the store.
    ///
    /// Respects `dedup_content`:
    /// - `false` (verbatim default): imports distinct-ID memories even if content matches.
    /// - `true`: skips memories whose canonicalized content already exists among active memories.
    pub fn import_ndjson(&mut self, ndjson: &str, dedup_content: bool) -> Result<usize, String> {
        if self.readonly {
            return Err("cannot import_ndjson: store opened read-only".to_string());
        }

        let mut existing_canonical: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        if dedup_content {
            for mem in self.snapshot.memories.values() {
                if !mem.deprecated {
                    existing_canonical.insert(tombstone_canonical(&mem.content));
                }
            }
        }

        let mut imported = 0usize;
        for (line_idx, raw_line) in ndjson.lines().enumerate() {
            let trimmed = raw_line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val = JsonValue::parse(trimmed)
                .map_err(|e| format!("NDJSON parse error on line {}: {e}", line_idx + 1))?;

            let rec_type = val
                .get("record_type")
                .and_then(JsonValue::as_str)
                .unwrap_or_else(|| {
                    if val.get("content").is_some() {
                        "memory"
                    } else {
                        "unknown"
                    }
                });

            match rec_type {
                "meta" => {
                    if let Some(seq) = val.get("next_seq").and_then(JsonValue::as_u64) {
                        if seq > self.snapshot.next_seq {
                            self.snapshot.next_seq = seq;
                        }
                    }
                }
                "memory" => {
                    let mem = memory_from_json(&val)?;
                    if self.snapshot.memories.contains_key(&mem.id) {
                        continue;
                    }
                    if dedup_content && !mem.deprecated {
                        let canon = tombstone_canonical(&mem.content);
                        if !existing_canonical.insert(canon) {
                            continue;
                        }
                    }
                    self.snapshot.memories.insert(mem.id.clone(), mem);
                    imported += 1;
                }
                "memory_edge" => {
                    let edge = memory_edge_from_json(&val)?;
                    if !self.snapshot.memory_edges.iter().any(|e| e.id == edge.id) {
                        self.snapshot.memory_edges.push(edge);
                        imported += 1;
                    }
                }
                "memory_doc_edge" => {
                    let edge = memory_doc_edge_from_json(&val)?;
                    if !self.snapshot.memory_doc_edges.contains(&edge) {
                        self.snapshot.memory_doc_edges.push(edge);
                        imported += 1;
                    }
                }
                "memory_graph_edge" => {
                    let edge = memory_graph_edge_from_json(&val)?;
                    if !self.snapshot.memory_graph_edges.contains(&edge) {
                        self.snapshot.memory_graph_edges.push(edge);
                        imported += 1;
                    }
                }
                "timeline" => {
                    let ev = timeline_event_from_json(&val)?;
                    if !self.snapshot.timeline.iter().any(|t| t.seq == ev.seq) {
                        if ev.seq >= self.snapshot.next_seq {
                            self.snapshot.next_seq = ev.seq.saturating_add(1);
                        }
                        self.snapshot.timeline.push(ev);
                        imported += 1;
                    }
                }
                "room" => {
                    let room = room_from_json(&val)?;
                    self.snapshot.rooms.insert(room.name.clone(), room);
                    imported += 1;
                }
                "room_alias" => {
                    let alias = req_str(&val, "alias")?;
                    let target = req_str(&val, "target")?;
                    self.snapshot.room_aliases.insert(alias, target);
                    imported += 1;
                }
                "tombstone" => {
                    let tomb = tombstone_from_json(&val)?;
                    self.snapshot.tombstones.insert(tomb.hash.clone(), tomb);
                    imported += 1;
                }
                "document" => {
                    let doc = document_from_json(&val)?;
                    self.snapshot.documents.insert(doc.id.clone(), doc);
                    imported += 1;
                }
                "skill" => {
                    let skill = skill_from_json(&val)?;
                    self.snapshot.skills.insert(skill.id.clone(), skill);
                    imported += 1;
                }
                "skill_ledger" => {
                    let entry = skill_ledger_from_json(&val)?;
                    if !self
                        .snapshot
                        .skill_ledger
                        .iter()
                        .any(|s| s.seq == entry.seq)
                    {
                        self.snapshot.skill_ledger.push(entry);
                        imported += 1;
                    }
                }
                "observation" => {
                    let obs = observation_from_json(&val)?;
                    self.snapshot.observations.insert(obs.id.clone(), obs);
                    imported += 1;
                }
                "maintenance_run" => {
                    let run = maintenance_run_from_json(&val)?;
                    if !self
                        .snapshot
                        .maintenance_runs
                        .iter()
                        .any(|r| r.run_id == run.run_id)
                    {
                        self.snapshot.maintenance_runs.push(run);
                        imported += 1;
                    }
                }
                "federated_ref" => {
                    let fref = federated_ref_from_json(&val)?;
                    self.snapshot.federated_refs.insert(fref.id.clone(), fref);
                    imported += 1;
                }
                other => {
                    return Err(format!(
                        "unsupported NDJSON record_type '{other}' on line {}",
                        line_idx + 1
                    ));
                }
            }
        }

        if imported > 0 {
            let meta = JsonValue::object(vec![
                ("imported", JsonValue::Int(imported as i64)),
                ("dedup_content", JsonValue::Bool(dedup_content)),
            ]);
            self.commit_frame("import_ndjson", &meta)?;
        }

        Ok(imported)
    }

    /// Record a successful backup timestamp in the store snapshot and WAL.
    pub fn record_backup(&mut self) -> Result<(), String> {
        if self.readonly {
            return Err("cannot record_backup: store opened read-only".to_string());
        }
        let ts = now_ms();
        self.snapshot.last_backup_at_ms = Some(ts);
        let payload = JsonValue::object(vec![("last_backup_at_ms", JsonValue::Int(ts))]);
        self.commit_frame("record_backup", &payload)
    }

    /// Return whole days elapsed since `last_backup_at_ms`, or `None` if never backed up.
    pub fn backup_age_days(&self, now_ts_ms: i64) -> Option<u64> {
        self.snapshot.last_backup_at_ms.map(|ts| {
            if now_ts_ms <= ts {
                0
            } else {
                ((now_ts_ms - ts) as u64) / 86_400_000
            }
        })
    }

    /// Strictly read-only verification of `state.snap` and `state.wal` recovery.
    /// Returns the number of valid committed WAL frames recovered, or an error if
    /// `state.snap` is corrupt or `state.wal` contains corrupt magic/CRC/UTF-8/JSON
    /// (or unparseable bytes with zero valid frames). A torn trailing frame after
    /// one or more valid committed frames (starting with `MWAL` but truncated at EOF)
    /// is tolerated as a power-loss tail recoverable by `open()`.
    pub fn verify_wal_recovery(home_dir: &Path) -> Result<usize, String> {
        let snap_path = home_dir.join("state.snap");
        let wal_path = home_dir.join("state.wal");

        let (mut snapshot, snap_lsn) = load_snapshot_file(&snap_path)?.unwrap_or_default();

        let (valid_frames, _, _, corrupt_reason) =
            replay_wal_file(&wal_path, &mut snapshot, snap_lsn, false)?;
        if let Some(reason) = corrupt_reason {
            return Err(reason);
        }
        Ok(valid_frames)
    }

    /// Stable SHA-256 identity fingerprint for this store (used by CLI/HTTP auto-proxy).
    pub fn store_identity_hash(&self) -> String {
        let canonical_dir = fs::canonicalize(&self.home_dir)
            .unwrap_or_else(|_| self.home_dir.clone())
            .to_string_lossy()
            .into_owned();
        sha256_hex(format!("{}:{}", self.snapshot.store_id, canonical_dir).as_bytes())
    }

    /// Number of uncompacted WAL frames currently tracked.
    pub fn wal_frame_count(&self) -> usize {
        self.wal_frames
    }
}

// ============================================================================
// Advisory Lockfile with Stale PID Detection & Zero-Window Rename Handoff
// ============================================================================

fn is_transient_fs_os_error(e: &io::Error) -> bool {
    #[cfg(windows)]
    {
        e.kind() == io::ErrorKind::PermissionDenied || matches!(e.raw_os_error(), Some(5 | 32 | 33))
    }
    #[cfg(not(windows))]
    {
        let _ = e;
        false
    }
}

fn is_retryable_lock_error(err: &str) -> bool {
    err.contains("locked by")
        || err.contains("concurrent lock handoff lost")
        || err.contains("transient store.lock contention")
        || err.contains("os error 5")
        || err.contains("os error 32")
        || err.contains("os error 33")
}

fn is_transient_only_lock_error(err: &str) -> bool {
    err.contains("transient store.lock contention")
        || err.contains("os error 5")
        || err.contains("os error 32")
        || err.contains("os error 33")
}

#[allow(dead_code)]
fn acquire_lock_transient_retry(home_dir: &Path, role: &str) -> Result<LockGuard, String> {
    let start = std::time::Instant::now();
    let wait = std::time::Duration::from_millis(500);
    let mut pause = std::time::Duration::from_millis(2);
    loop {
        match acquire_lock_with_role(home_dir, role) {
            Ok(g) => return Ok(g),
            Err(e) => {
                if !is_transient_only_lock_error(&e) || start.elapsed() >= wait {
                    return Err(e);
                }
                std::thread::sleep(pause);
                pause = (pause * 2).min(std::time::Duration::from_millis(25));
            }
        }
    }
}

/// Bounded lock acquisition for `MnemaStore::open` / CLI commands:
/// retries short-lived active-PID contention (e.g. concurrent `mnema remember` processes)
/// up to 5 seconds, while still failing fast when a long-lived `mnema-serve` daemon holds
/// the lock (or after 350ms when the current process itself already holds the lock).
fn acquire_lock_for_open(home_dir: &Path, role: &str) -> Result<LockGuard, String> {
    let start = std::time::Instant::now();
    let self_pid_marker = format!("PID {}", std::process::id());
    let mut pause = std::time::Duration::from_millis(4);
    loop {
        match acquire_lock_with_role(home_dir, role) {
            Ok(g) => return Ok(g),
            Err(e) => {
                if e.contains("locked by mnema-serve") || !is_retryable_lock_error(&e) {
                    return Err(e);
                }
                let budget = if e.contains(&self_pid_marker) {
                    std::time::Duration::from_millis(350)
                } else {
                    std::time::Duration::from_secs(5)
                };
                if start.elapsed() >= budget {
                    return Err(e);
                }
                std::thread::sleep(pause);
                pause = (pause * 2).min(std::time::Duration::from_millis(25));
            }
        }
    }
}

fn acquire_lock_with_retry(
    home_dir: &Path,
    wait: std::time::Duration,
) -> Result<LockGuard, String> {
    let start = std::time::Instant::now();
    let mut pause = std::time::Duration::from_millis(2);
    loop {
        match acquire_lock_with_role(home_dir, "mnema") {
            Ok(g) => return Ok(g),
            Err(e) => {
                if !is_retryable_lock_error(&e) || start.elapsed() >= wait {
                    return Err(e);
                }
                std::thread::sleep(pause);
                pause = (pause * 2).min(std::time::Duration::from_millis(25));
            }
        }
    }
}

fn format_lock_held_error(home_dir: &Path, existing: &str) -> String {
    let existing_pid = parse_lock_pid(existing);
    let role = parse_lock_role(existing);
    if role.as_deref() == Some("mnema-serve") {
        let holder = existing_pid
            .map(|p| format!("PID {p}"))
            .unwrap_or_else(|| "unknown PID".to_string());
        format!(
            "store '{}' is locked by mnema-serve ({holder}); stop mnema-serve or proxy via MNEMA_SERVER_URL",
            home_dir.display()
        )
    } else {
        let holder = existing_pid
            .map(|p| format!("PID {p}"))
            .unwrap_or_else(|| "another process".to_string());
        format!(
            "store '{}' is locked by active {holder}",
            home_dir.display()
        )
    }
}

fn acquire_lock_with_role(home_dir: &Path, role: &str) -> Result<LockGuard, String> {
    let lock_path = home_dir.join("store.lock");
    let pid = std::process::id();
    let owner_token = format!("{pid}\n{}\n{}\n{role}\n", now_ms(), id_hex(16));

    // Fast path: atomic exclusive creation.
    if let Some(_held) = try_create_new_lock(&lock_path, &owner_token)? {
        return Ok(LockGuard {
            path: lock_path,
            owner_token,
            #[cfg(windows)]
            _file: Some(_held),
        });
    }

    // Contention / stale-lock path.
    let existing = fs::read_to_string(&lock_path).unwrap_or_default();
    let existing_pid = parse_lock_pid(&existing);
    if existing_pid == Some(pid) {
        if parse_lock_role(&existing).as_deref() == Some("mnema-serve") {
            return Err(format_lock_held_error(home_dir, &existing));
        }
        return Err(format!(
            "store '{}' is already locked by current process (PID {pid})",
            home_dir.display()
        ));
    }

    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // On Windows, live lock holders keep `store.lock` open with FILE_SHARE_READ (1),
        // so write-opening succeeds if and only if no live process holds the lock.
        let mut opts = OpenOptions::new();
        opts.write(true).share_mode(1);
        match opts.open(&lock_path) {
            Ok(mut f) => {
                f.set_len(0)
                    .and_then(|()| f.write_all(owner_token.as_bytes()))
                    .and_then(|()| f.sync_all())
                    .map_err(|e| format!("failed stale-lock handoff: {e}"))?;
                Ok(LockGuard {
                    path: lock_path,
                    owner_token,
                    _file: Some(f),
                })
            }
            Err(e) if is_transient_fs_os_error(&e) => {
                Err(format_lock_held_error(home_dir, &existing))
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if let Some(held) = try_create_new_lock(&lock_path, &owner_token)? {
                    return Ok(LockGuard {
                        path: lock_path,
                        owner_token,
                        _file: Some(held),
                    });
                }
                Err("concurrent lock handoff lost to another process".to_string())
            }
            Err(e) => Err(format!("failed to inspect store.lock: {e}")),
        }
    }

    #[cfg(not(windows))]
    {
        if let Some(other_pid) = existing_pid {
            if is_pid_alive(other_pid) {
                return Err(format_lock_held_error(home_dir, &existing));
            }
        }

        // Stale lock detected: perform zero-window atomic rename handoff so `store.lock`
        // never disappears between unlink and recreate.
        let tmp_lock = home_dir.join(format!("store.lock.{}.tmp", id_hex(8)));
        write_new_file_0600(&tmp_lock, owner_token.as_bytes())?;
        if let Err(e) = rename_with_retry(&tmp_lock, &lock_path) {
            let _ = fs::remove_file(&tmp_lock);
            return Err(format!("failed atomic stale-lock handoff: {e}"));
        }

        // Verify we won any simultaneous rename race.
        let after = fs::read_to_string(&lock_path)
            .map_err(|e| format!("failed to verify lock ownership: {e}"))?;
        if after != owner_token {
            return Err("concurrent lock handoff lost to another process".to_string());
        }

        Ok(LockGuard {
            path: lock_path,
            owner_token,
        })
    }
}

fn try_create_new_lock(lock_path: &Path, content: &str) -> Result<Option<File>, String> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // Allow readers (`fs::read_to_string`) while blocking concurrent writers/renamers.
        opts.share_mode(1);
    }
    match opts.open(lock_path) {
        Ok(mut f) => {
            f.write_all(content.as_bytes())
                .map_err(|e| format!("failed to write store.lock: {e}"))?;
            f.sync_all()
                .map_err(|e| format!("failed to sync store.lock: {e}"))?;
            Ok(Some(f))
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => Ok(None),
        Err(e) if is_transient_fs_os_error(&e) => {
            Err(format!("transient store.lock contention: {e}"))
        }
        Err(e) => Err(format!("failed to create store.lock: {e}")),
    }
}

fn parse_lock_pid(content: &str) -> Option<u32> {
    content.lines().next()?.trim().parse::<u32>().ok()
}

fn parse_lock_role(content: &str) -> Option<String> {
    content
        .lines()
        .nth(3)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn rename_with_retry(from: &Path, to: &Path) -> io::Result<()> {
    let mut pause = std::time::Duration::from_millis(5);
    for attempt in 0..8 {
        match fs::rename(from, to) {
            Ok(()) => return Ok(()),
            Err(e) if is_transient_fs_os_error(&e) && attempt < 7 => {
                std::thread::sleep(pause);
                pause = (pause * 2).min(std::time::Duration::from_millis(50));
            }
            Err(e) => return Err(e),
        }
    }
    fs::rename(from, to)
}

#[cfg(not(windows))]
fn is_pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    if pid == std::process::id() {
        return true;
    }
    #[cfg(target_os = "linux")]
    {
        Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        use std::time::Duration;
        let pid_str = pid.to_string();
        match crate::velum::os_tools::run_with_deadline(
            "kill",
            &["-0", &pid_str],
            None,
            Duration::from_secs(2),
            4096,
            &[],
        ) {
            Ok(out) => {
                if out.exit_code == 0 {
                    true
                } else {
                    let stderr = String::from_utf8_lossy(&out.stderr).to_ascii_lowercase();
                    stderr.contains("operation not permitted") || stderr.contains("eperm")
                }
            }
            Err(_) => false,
        }
    }
    #[cfg(not(unix))]
    {
        false
    }
}

// ============================================================================
// Binary Snapshot & WAL Framing
// ============================================================================

fn write_new_file_0600(path: &Path, data: &[u8]) -> Result<(), String> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts
        .open(path)
        .map_err(|e| format!("failed to create '{}': {e}", path.display()))?;
    if let Err(e) = f.write_all(data).and_then(|()| f.sync_all()) {
        let _ = fs::remove_file(path);
        return Err(format!("failed to write '{}': {e}", path.display()));
    }
    Ok(())
}

fn atomic_write_file(dir: &Path, target: &Path, data: &[u8]) -> Result<(), String> {
    let name = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("state");
    let tmp = dir.join(format!("{name}.{}.tmp", id_hex(8)));
    write_new_file_0600(&tmp, data)?;
    if let Err(e) = rename_with_retry(&tmp, target) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("failed to rename into '{}': {e}", target.display()));
    }
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
    Ok(())
}

fn open_wal_append(wal_path: &Path) -> Result<File, String> {
    let mut opts = OpenOptions::new();
    opts.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(wal_path)
        .map_err(|e| format!("failed to open WAL '{}': {e}", wal_path.display()))
}

fn encode_snapshot_bytes(snapshot: &StoreSnapshot, lsn: u64) -> Result<Vec<u8>, String> {
    let mut obj = snapshot_to_json(snapshot);
    obj.set_key("_lsn", JsonValue::Int(lsn as i64));
    let payload = obj.to_json_string().into_bytes();
    let len_u32 = u32::try_from(payload.len())
        .map_err(|_| "snapshot exceeds 4 GiB framing limit".to_string())?;

    let mut buf = Vec::with_capacity(16 + payload.len());
    buf.extend_from_slice(SNAP_MAGIC);
    buf.extend_from_slice(&SNAP_VERSION.to_le_bytes());
    buf.extend_from_slice(&len_u32.to_le_bytes());
    buf.extend_from_slice(&payload);
    let checksum = crc32c(&buf);
    buf.extend_from_slice(&checksum.to_le_bytes());
    Ok(buf)
}

fn load_snapshot_file(path: &Path) -> Result<Option<(StoreSnapshot, u64)>, String> {
    if !path.exists() {
        return Ok(None);
    }
    let bytes =
        fs::read(path).map_err(|e| format!("failed to read snapshot '{}': {e}", path.display()))?;
    if bytes.len() < 16 {
        return Err("corrupt state.snap: file too short".to_string());
    }
    if &bytes[0..4] != SNAP_MAGIC {
        return Err("corrupt state.snap: invalid magic header".to_string());
    }
    let ver = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if ver != SNAP_VERSION {
        return Err(format!("unsupported state.snap version {ver}"));
    }
    let payload_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    if 12usize.saturating_add(payload_len).saturating_add(4) != bytes.len() {
        return Err("corrupt state.snap: payload length mismatch".to_string());
    }
    let body_end = 12 + payload_len;
    let stored_crc = u32::from_le_bytes([
        bytes[body_end],
        bytes[body_end + 1],
        bytes[body_end + 2],
        bytes[body_end + 3],
    ]);
    let computed_crc = crc32c(&bytes[..body_end]);
    if stored_crc != computed_crc {
        return Err(format!(
            "corrupt state.snap: CRC32C mismatch (expected 0x{stored_crc:08x}, got 0x{computed_crc:08x})"
        ));
    }

    let text = std::str::from_utf8(&bytes[12..body_end])
        .map_err(|e| format!("corrupt state.snap: invalid UTF-8: {e}"))?;
    let val =
        JsonValue::parse(text).map_err(|e| format!("corrupt state.snap: invalid JSON: {e}"))?;
    let lsn = val.get("_lsn").and_then(JsonValue::as_u64).unwrap_or(0);
    let snap = snapshot_from_json(&val)?;
    Ok(Some((snap, lsn)))
}

fn encode_wal_frame(payload: &[u8]) -> Result<Vec<u8>, String> {
    let len_u32 = u32::try_from(payload.len())
        .map_err(|_| "WAL frame exceeds 4 GiB framing limit".to_string())?;
    let mut frame = Vec::with_capacity(12 + payload.len());
    frame.extend_from_slice(WAL_MAGIC);
    frame.extend_from_slice(&len_u32.to_le_bytes());
    frame.extend_from_slice(payload);
    let crc = crc32c(&frame);
    frame.extend_from_slice(&crc.to_le_bytes());
    Ok(frame)
}

fn replay_wal_file(
    wal_path: &Path,
    snapshot: &mut StoreSnapshot,
    snap_lsn: u64,
    truncate_torn: bool,
) -> Result<(usize, u64, u64, Option<String>), String> {
    if !wal_path.exists() {
        return Ok((0, 0, snap_lsn, None));
    }
    let bytes = fs::read(wal_path)
        .map_err(|e| format!("failed to read WAL '{}': {e}", wal_path.display()))?;
    let mut offset = 0usize;
    let mut valid_frames = 0usize;
    let mut last_lsn = snap_lsn;
    let mut corrupt_reason: Option<String> = None;

    while offset < bytes.len() {
        let rem = bytes.len() - offset;
        // Need at least magic(4) + len(4) + crc(4) = 12 bytes.
        if rem < 12 {
            let looks_like_torn_magic = rem <= 4 && WAL_MAGIC.starts_with(&bytes[offset..])
                || (rem >= 4 && &bytes[offset..offset + 4] == WAL_MAGIC);
            if valid_frames == 0 || !looks_like_torn_magic {
                corrupt_reason = Some(format!(
                    "corrupt state.wal: {rem} trailing/truncated byte(s) at offset {offset}"
                ));
            }
            break;
        }
        if &bytes[offset..offset + 4] != WAL_MAGIC {
            corrupt_reason = Some(format!(
                "corrupt state.wal: invalid WAL magic at offset {offset} ({rem} byte(s) remaining)"
            ));
            break;
        }
        let len = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let Some(frame_end) = offset.checked_add(12).and_then(|v| v.checked_add(len)) else {
            corrupt_reason = Some(format!(
                "corrupt state.wal: frame length overflow at offset {offset}"
            ));
            break;
        };
        if frame_end > bytes.len() {
            // Truncated trailing WAL frame: only tolerated as power-loss tail after >=1 valid frame.
            if valid_frames == 0 {
                corrupt_reason = Some(format!(
                    "corrupt state.wal: truncated frame at offset 0 ({rem} byte(s), 0 valid frames)"
                ));
            }
            break;
        }
        let payload_end = offset + 8 + len;
        let stored_crc = u32::from_le_bytes([
            bytes[payload_end],
            bytes[payload_end + 1],
            bytes[payload_end + 2],
            bytes[payload_end + 3],
        ]);
        let computed_crc = crc32c(&bytes[offset..payload_end]);
        if stored_crc != computed_crc {
            corrupt_reason = Some(format!(
                "corrupt state.wal: CRC32C mismatch at offset {offset}"
            ));
            break;
        }
        let Ok(text) = std::str::from_utf8(&bytes[offset + 8..payload_end]) else {
            corrupt_reason = Some(format!(
                "corrupt state.wal: invalid UTF-8 payload at offset {offset}"
            ));
            break;
        };
        let Ok(frame_val) = JsonValue::parse(text) else {
            corrupt_reason = Some(format!(
                "corrupt state.wal: invalid JSON payload at offset {offset}"
            ));
            break;
        };

        let frame_lsn = frame_val
            .get("lsn")
            .and_then(JsonValue::as_u64)
            .unwrap_or(last_lsn.saturating_add(1));

        if frame_lsn > snap_lsn {
            if let Some(delta) = frame_val.get("delta") {
                apply_delta_json(snapshot, delta)?;
            } else if let Some(full) = frame_val.get("snapshot") {
                *snapshot = snapshot_from_json(full)?;
            }
            if frame_lsn > last_lsn {
                last_lsn = frame_lsn;
            }
        }

        valid_frames += 1;
        offset = frame_end;
    }

    if truncate_torn && corrupt_reason.is_none() && offset < bytes.len() {
        let f = OpenOptions::new()
            .write(true)
            .open(wal_path)
            .map_err(|e| format!("failed to open WAL for torn-tail truncation: {e}"))?;
        f.set_len(offset as u64)
            .map_err(|e| format!("failed to truncate torn WAL tail: {e}"))?;
        f.sync_data()
            .map_err(|e| format!("failed to sync truncated WAL: {e}"))?;
    }

    Ok((valid_frames, offset as u64, last_lsn, corrupt_reason))
}

// ============================================================================
// Lossless Snapshot Delta Computation & Replay
// ============================================================================

fn compute_delta_json(old: &StoreSnapshot, cur: &StoreSnapshot) -> JsonValue {
    let mut entries: Vec<(String, JsonValue)> = Vec::new();

    if old.schema_version != cur.schema_version {
        entries.push((
            "schema_version".to_string(),
            JsonValue::Int(cur.schema_version as i64),
        ));
    }
    if old.store_id != cur.store_id {
        entries.push(("store_id".to_string(), JsonValue::Str(cur.store_id.clone())));
    }
    if old.last_backup_at_ms != cur.last_backup_at_ms {
        entries.push((
            "last_backup_at_ms".to_string(),
            opt_i64_json(cur.last_backup_at_ms),
        ));
    }
    if old.next_seq != cur.next_seq {
        entries.push(("next_seq".to_string(), JsonValue::Int(cur.next_seq as i64)));
    }

    diff_map(
        &old.memories,
        &cur.memories,
        "memories",
        memory_to_json_full,
        &mut entries,
    );
    diff_vec(
        &old.memory_edges,
        &cur.memory_edges,
        "memory_edges",
        memory_edge_to_json,
        &mut entries,
    );
    diff_vec(
        &old.memory_doc_edges,
        &cur.memory_doc_edges,
        "memory_doc_edges",
        memory_doc_edge_to_json,
        &mut entries,
    );
    diff_vec(
        &old.memory_graph_edges,
        &cur.memory_graph_edges,
        "memory_graph_edges",
        memory_graph_edge_to_json,
        &mut entries,
    );
    diff_vec(
        &old.timeline,
        &cur.timeline,
        "timeline",
        timeline_event_to_json,
        &mut entries,
    );
    diff_map(&old.rooms, &cur.rooms, "rooms", room_to_json, &mut entries);
    diff_string_map(
        &old.room_aliases,
        &cur.room_aliases,
        "room_aliases",
        &mut entries,
    );
    diff_map(
        &old.tombstones,
        &cur.tombstones,
        "tombstones",
        tombstone_to_json,
        &mut entries,
    );
    diff_map(
        &old.documents,
        &cur.documents,
        "documents",
        document_to_json,
        &mut entries,
    );
    diff_map(
        &old.skills,
        &cur.skills,
        "skills",
        skill_to_json,
        &mut entries,
    );
    diff_vec(
        &old.skill_ledger,
        &cur.skill_ledger,
        "skill_ledger",
        skill_ledger_to_json,
        &mut entries,
    );
    diff_map(
        &old.observations,
        &cur.observations,
        "observations",
        observation_to_json,
        &mut entries,
    );
    diff_vec(
        &old.maintenance_runs,
        &cur.maintenance_runs,
        "maintenance_runs",
        maintenance_run_to_json,
        &mut entries,
    );
    diff_map(
        &old.federated_refs,
        &cur.federated_refs,
        "federated_refs",
        federated_ref_to_json,
        &mut entries,
    );

    JsonValue::Object(entries)
}

fn diff_map<T: PartialEq>(
    old: &BTreeMap<String, T>,
    cur: &BTreeMap<String, T>,
    name: &str,
    encode: fn(&T) -> JsonValue,
    out: &mut Vec<(String, JsonValue)>,
) {
    let mut upserts = Vec::new();
    for (k, v) in cur {
        let changed = match old.get(k) {
            Some(ov) => ov != v,
            None => true,
        };
        if changed {
            upserts.push(encode(v));
        }
    }
    let mut deletes = Vec::new();
    for k in old.keys() {
        if !cur.contains_key(k) {
            deletes.push(JsonValue::Str(k.clone()));
        }
    }
    if !upserts.is_empty() {
        out.push((format!("{name}_upsert"), JsonValue::Array(upserts)));
    }
    if !deletes.is_empty() {
        out.push((format!("{name}_delete"), JsonValue::Array(deletes)));
    }
}

fn diff_string_map(
    old: &BTreeMap<String, String>,
    cur: &BTreeMap<String, String>,
    name: &str,
    out: &mut Vec<(String, JsonValue)>,
) {
    let mut upserts = Vec::new();
    for (k, v) in cur {
        if old.get(k) != Some(v) {
            upserts.push((k.clone(), JsonValue::Str(v.clone())));
        }
    }
    let mut deletes = Vec::new();
    for k in old.keys() {
        if !cur.contains_key(k) {
            deletes.push(JsonValue::Str(k.clone()));
        }
    }
    if !upserts.is_empty() {
        out.push((format!("{name}_upsert"), JsonValue::Object(upserts)));
    }
    if !deletes.is_empty() {
        out.push((format!("{name}_delete"), JsonValue::Array(deletes)));
    }
}

fn diff_vec<T: PartialEq>(
    old: &[T],
    cur: &[T],
    name: &str,
    encode: fn(&T) -> JsonValue,
    out: &mut Vec<(String, JsonValue)>,
) {
    if old == cur {
        return;
    }
    if cur.len() > old.len() && &cur[..old.len()] == old {
        let appended: Vec<JsonValue> = cur[old.len()..].iter().map(encode).collect();
        out.push((format!("{name}_append"), JsonValue::Array(appended)));
    } else {
        let full: Vec<JsonValue> = cur.iter().map(encode).collect();
        out.push((format!("{name}_replace"), JsonValue::Array(full)));
    }
}

fn sync_committed_snapshot(committed: &mut StoreSnapshot, cur: &StoreSnapshot) {
    committed.schema_version = cur.schema_version;
    if committed.store_id != cur.store_id {
        committed.store_id = cur.store_id.clone();
    }
    committed.last_backup_at_ms = cur.last_backup_at_ms;
    committed.next_seq = cur.next_seq;

    sync_map(&mut committed.memories, &cur.memories);
    sync_vec(&mut committed.memory_edges, &cur.memory_edges);
    sync_vec(&mut committed.memory_doc_edges, &cur.memory_doc_edges);
    sync_vec(&mut committed.memory_graph_edges, &cur.memory_graph_edges);
    sync_vec(&mut committed.timeline, &cur.timeline);
    sync_map(&mut committed.rooms, &cur.rooms);
    sync_map(&mut committed.room_aliases, &cur.room_aliases);
    sync_map(&mut committed.tombstones, &cur.tombstones);
    sync_map(&mut committed.documents, &cur.documents);
    sync_map(&mut committed.skills, &cur.skills);
    sync_vec(&mut committed.skill_ledger, &cur.skill_ledger);
    sync_map(&mut committed.observations, &cur.observations);
    sync_vec(&mut committed.maintenance_runs, &cur.maintenance_runs);
    sync_map(&mut committed.federated_refs, &cur.federated_refs);
}

fn sync_map<T: Clone + PartialEq>(dst: &mut BTreeMap<String, T>, src: &BTreeMap<String, T>) {
    let to_remove: Vec<String> = dst
        .keys()
        .filter(|k| !src.contains_key(*k))
        .cloned()
        .collect();
    for k in to_remove {
        dst.remove(&k);
    }
    for (k, v) in src {
        let needs_update = match dst.get(k) {
            Some(ov) => ov != v,
            None => true,
        };
        if needs_update {
            dst.insert(k.clone(), v.clone());
        }
    }
}

fn sync_vec<T: Clone + PartialEq>(dst: &mut Vec<T>, src: &[T]) {
    if dst.as_slice() == src {
        return;
    }
    if src.len() > dst.len() && &src[..dst.len()] == dst.as_slice() {
        dst.extend_from_slice(&src[dst.len()..]);
    } else {
        dst.clear();
        dst.extend_from_slice(src);
    }
}

fn apply_delta_json(snap: &mut StoreSnapshot, delta: &JsonValue) -> Result<(), String> {
    if let Some(v) = delta.get("schema_version").and_then(JsonValue::as_u64) {
        snap.schema_version = v as u32;
    }
    if let Some(s) = delta.get("store_id").and_then(JsonValue::as_str) {
        snap.store_id = s.to_string();
    }
    if let Some(v) = delta.get("last_backup_at_ms") {
        snap.last_backup_at_ms = v.as_i64();
    }
    if let Some(v) = delta.get("next_seq").and_then(JsonValue::as_u64) {
        snap.next_seq = v;
    }

    apply_map_delta(
        &mut snap.memories,
        delta,
        "memories",
        memory_from_json,
        |m| m.id.clone(),
    )?;
    apply_vec_delta(
        &mut snap.memory_edges,
        delta,
        "memory_edges",
        memory_edge_from_json,
    )?;
    apply_vec_delta(
        &mut snap.memory_doc_edges,
        delta,
        "memory_doc_edges",
        memory_doc_edge_from_json,
    )?;
    apply_vec_delta(
        &mut snap.memory_graph_edges,
        delta,
        "memory_graph_edges",
        memory_graph_edge_from_json,
    )?;
    apply_vec_delta(
        &mut snap.timeline,
        delta,
        "timeline",
        timeline_event_from_json,
    )?;
    apply_map_delta(&mut snap.rooms, delta, "rooms", room_from_json, |r| {
        r.name.clone()
    })?;
    if let Some(obj) = delta
        .get("room_aliases_upsert")
        .and_then(JsonValue::as_object)
    {
        for (k, v) in obj {
            if let Some(s) = v.as_str() {
                snap.room_aliases.insert(k.clone(), s.to_string());
            }
        }
    }
    if let Some(arr) = delta
        .get("room_aliases_delete")
        .and_then(JsonValue::as_array)
    {
        for k in arr {
            if let Some(s) = k.as_str() {
                snap.room_aliases.remove(s);
            }
        }
    }
    apply_map_delta(
        &mut snap.tombstones,
        delta,
        "tombstones",
        tombstone_from_json,
        |t| t.hash.clone(),
    )?;
    apply_map_delta(
        &mut snap.documents,
        delta,
        "documents",
        document_from_json,
        |d| d.id.clone(),
    )?;
    apply_map_delta(&mut snap.skills, delta, "skills", skill_from_json, |s| {
        s.id.clone()
    })?;
    apply_vec_delta(
        &mut snap.skill_ledger,
        delta,
        "skill_ledger",
        skill_ledger_from_json,
    )?;
    apply_map_delta(
        &mut snap.observations,
        delta,
        "observations",
        observation_from_json,
        |o| o.id.clone(),
    )?;
    apply_vec_delta(
        &mut snap.maintenance_runs,
        delta,
        "maintenance_runs",
        maintenance_run_from_json,
    )?;
    apply_map_delta(
        &mut snap.federated_refs,
        delta,
        "federated_refs",
        federated_ref_from_json,
        |f| f.id.clone(),
    )?;

    Ok(())
}

fn apply_map_delta<T>(
    map: &mut BTreeMap<String, T>,
    delta: &JsonValue,
    name: &str,
    decode: fn(&JsonValue) -> Result<T, String>,
    key_of: fn(&T) -> String,
) -> Result<(), String> {
    if let Some(arr) = delta
        .get(&format!("{name}_delete"))
        .and_then(JsonValue::as_array)
    {
        for k in arr {
            if let Some(s) = k.as_str() {
                map.remove(s);
            }
        }
    }
    if let Some(arr) = delta
        .get(&format!("{name}_upsert"))
        .and_then(JsonValue::as_array)
    {
        for item in arr {
            let val = decode(item)?;
            let k = key_of(&val);
            map.insert(k, val);
        }
    }
    Ok(())
}

fn apply_vec_delta<T>(
    vec: &mut Vec<T>,
    delta: &JsonValue,
    name: &str,
    decode: fn(&JsonValue) -> Result<T, String>,
) -> Result<(), String> {
    if let Some(arr) = delta
        .get(&format!("{name}_replace"))
        .and_then(JsonValue::as_array)
    {
        vec.clear();
        vec.reserve(arr.len());
        for item in arr {
            vec.push(decode(item)?);
        }
    } else if let Some(arr) = delta
        .get(&format!("{name}_append"))
        .and_then(JsonValue::as_array)
    {
        vec.reserve(arr.len());
        for item in arr {
            vec.push(decode(item)?);
        }
    }
    Ok(())
}

// ============================================================================
// Complete JSON Codecs for StoreSnapshot & All Domain Types
// ============================================================================

pub fn snapshot_to_json(snap: &StoreSnapshot) -> JsonValue {
    let mut aliases = Vec::with_capacity(snap.room_aliases.len());
    for (k, v) in &snap.room_aliases {
        aliases.push((k.clone(), JsonValue::Str(v.clone())));
    }
    JsonValue::object(vec![
        ("schema_version", JsonValue::Int(snap.schema_version as i64)),
        ("store_id", JsonValue::Str(snap.store_id.clone())),
        ("last_backup_at_ms", opt_i64_json(snap.last_backup_at_ms)),
        ("next_seq", JsonValue::Int(snap.next_seq as i64)),
        (
            "memories",
            JsonValue::Array(snap.memories.values().map(memory_to_json_full).collect()),
        ),
        (
            "memory_edges",
            JsonValue::Array(snap.memory_edges.iter().map(memory_edge_to_json).collect()),
        ),
        (
            "memory_doc_edges",
            JsonValue::Array(
                snap.memory_doc_edges
                    .iter()
                    .map(memory_doc_edge_to_json)
                    .collect(),
            ),
        ),
        (
            "memory_graph_edges",
            JsonValue::Array(
                snap.memory_graph_edges
                    .iter()
                    .map(memory_graph_edge_to_json)
                    .collect(),
            ),
        ),
        (
            "timeline",
            JsonValue::Array(snap.timeline.iter().map(timeline_event_to_json).collect()),
        ),
        (
            "rooms",
            JsonValue::Array(snap.rooms.values().map(room_to_json).collect()),
        ),
        ("room_aliases", JsonValue::Object(aliases)),
        (
            "tombstones",
            JsonValue::Array(snap.tombstones.values().map(tombstone_to_json).collect()),
        ),
        (
            "documents",
            JsonValue::Array(snap.documents.values().map(document_to_json).collect()),
        ),
        (
            "skills",
            JsonValue::Array(snap.skills.values().map(skill_to_json).collect()),
        ),
        (
            "skill_ledger",
            JsonValue::Array(snap.skill_ledger.iter().map(skill_ledger_to_json).collect()),
        ),
        (
            "observations",
            JsonValue::Array(
                snap.observations
                    .values()
                    .map(observation_to_json)
                    .collect(),
            ),
        ),
        (
            "maintenance_runs",
            JsonValue::Array(
                snap.maintenance_runs
                    .iter()
                    .map(maintenance_run_to_json)
                    .collect(),
            ),
        ),
        (
            "federated_refs",
            JsonValue::Array(
                snap.federated_refs
                    .values()
                    .map(federated_ref_to_json)
                    .collect(),
            ),
        ),
    ])
}

pub fn snapshot_from_json(v: &JsonValue) -> Result<StoreSnapshot, String> {
    let mut snap = StoreSnapshot {
        schema_version: v
            .get("schema_version")
            .and_then(JsonValue::as_u64)
            .unwrap_or(u64::from(SCHEMA_VERSION)) as u32,
        store_id: v
            .get("store_id")
            .and_then(JsonValue::as_str)
            .map(ToString::to_string)
            .unwrap_or_else(crate::velum::crypto::uuid_v7),
        last_backup_at_ms: v.get("last_backup_at_ms").and_then(JsonValue::as_i64),
        next_seq: v.get("next_seq").and_then(JsonValue::as_u64).unwrap_or(1),
        ..StoreSnapshot::default()
    };

    if let Some(arr) = v.get("memories").and_then(JsonValue::as_array) {
        for item in arr {
            let m = memory_from_json(item)?;
            snap.memories.insert(m.id.clone(), m);
        }
    }
    if let Some(arr) = v.get("memory_edges").and_then(JsonValue::as_array) {
        for item in arr {
            snap.memory_edges.push(memory_edge_from_json(item)?);
        }
    }
    if let Some(arr) = v.get("memory_doc_edges").and_then(JsonValue::as_array) {
        for item in arr {
            snap.memory_doc_edges.push(memory_doc_edge_from_json(item)?);
        }
    }
    if let Some(arr) = v.get("memory_graph_edges").and_then(JsonValue::as_array) {
        for item in arr {
            snap.memory_graph_edges
                .push(memory_graph_edge_from_json(item)?);
        }
    }
    if let Some(arr) = v.get("timeline").and_then(JsonValue::as_array) {
        for item in arr {
            snap.timeline.push(timeline_event_from_json(item)?);
        }
    }
    if let Some(arr) = v.get("rooms").and_then(JsonValue::as_array) {
        for item in arr {
            let r = room_from_json(item)?;
            snap.rooms.insert(r.name.clone(), r);
        }
    }
    if let Some(obj) = v.get("room_aliases").and_then(JsonValue::as_object) {
        for (k, val) in obj {
            if let Some(s) = val.as_str() {
                snap.room_aliases.insert(k.clone(), s.to_string());
            }
        }
    }
    if let Some(arr) = v.get("tombstones").and_then(JsonValue::as_array) {
        for item in arr {
            let t = tombstone_from_json(item)?;
            snap.tombstones.insert(t.hash.clone(), t);
        }
    }
    if let Some(arr) = v.get("documents").and_then(JsonValue::as_array) {
        for item in arr {
            let d = document_from_json(item)?;
            snap.documents.insert(d.id.clone(), d);
        }
    }
    if let Some(arr) = v.get("skills").and_then(JsonValue::as_array) {
        for item in arr {
            let s = skill_from_json(item)?;
            snap.skills.insert(s.id.clone(), s);
        }
    }
    if let Some(arr) = v.get("skill_ledger").and_then(JsonValue::as_array) {
        for item in arr {
            snap.skill_ledger.push(skill_ledger_from_json(item)?);
        }
    }
    if let Some(arr) = v.get("observations").and_then(JsonValue::as_array) {
        for item in arr {
            let o = observation_from_json(item)?;
            snap.observations.insert(o.id.clone(), o);
        }
    }
    if let Some(arr) = v.get("maintenance_runs").and_then(JsonValue::as_array) {
        for item in arr {
            snap.maintenance_runs.push(maintenance_run_from_json(item)?);
        }
    }
    if let Some(arr) = v.get("federated_refs").and_then(JsonValue::as_array) {
        for item in arr {
            let f = federated_ref_from_json(item)?;
            snap.federated_refs.insert(f.id.clone(), f);
        }
    }

    Ok(snap)
}

fn opt_str_json(opt: &Option<String>) -> JsonValue {
    match opt {
        Some(s) => JsonValue::Str(s.clone()),
        None => JsonValue::Null,
    }
}

fn opt_i64_json(opt: Option<i64>) -> JsonValue {
    match opt {
        Some(v) => JsonValue::Int(v),
        None => JsonValue::Null,
    }
}

fn opt_vec_f32_json(opt: &Option<Vec<f32>>) -> JsonValue {
    match opt {
        Some(v) => JsonValue::Array(v.iter().map(|&f| JsonValue::Float(f64::from(f))).collect()),
        None => JsonValue::Null,
    }
}

fn parse_opt_vec_f32(v: Option<&JsonValue>) -> Option<Vec<f32>> {
    let arr = v?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(item.as_f64()? as f32);
    }
    Some(out)
}

fn parse_str_vec(v: Option<&JsonValue>) -> Vec<String> {
    v.and_then(JsonValue::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(JsonValue::as_str)
                .map(ToString::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn req_str(v: &JsonValue, key: &str) -> Result<String, String> {
    v.get(key)
        .and_then(JsonValue::as_str)
        .map(ToString::to_string)
        .ok_or_else(|| format!("missing string field '{key}'"))
}

fn opt_str(v: &JsonValue, key: &str) -> Option<String> {
    v.get(key)
        .and_then(JsonValue::as_str)
        .map(ToString::to_string)
}

pub fn memory_to_json_full(m: &MemoryRecord) -> JsonValue {
    let mut obj = m.to_json();
    obj.set_key("embedding", opt_vec_f32_json(&m.embedding));
    obj
}

pub fn memory_from_json(v: &JsonValue) -> Result<MemoryRecord, String> {
    let mut metadata = BTreeMap::new();
    if let Some(obj) = v.get("metadata").and_then(JsonValue::as_object) {
        for (k, val) in obj {
            if let Some(s) = val.as_str() {
                metadata.insert(k.clone(), s.to_string());
            }
        }
    }
    let content = req_str(v, "content")?;
    let id = v
        .get("id")
        .and_then(JsonValue::as_str)
        .map(ToString::to_string)
        .unwrap_or_else(crate::velum::crypto::uuid_v7);
    let created_at_ms = v
        .get("created_at_ms")
        .and_then(JsonValue::as_i64)
        .unwrap_or_else(now_ms);
    let source_hash = v
        .get("source_hash")
        .and_then(JsonValue::as_str)
        .map(ToString::to_string)
        .unwrap_or_else(|| sha256_hex(content.as_bytes()));

    Ok(MemoryRecord {
        id,
        content,
        tags: parse_str_vec(v.get("tags")),
        metadata,
        created_at_ms,
        updated_at_ms: v
            .get("updated_at_ms")
            .and_then(JsonValue::as_i64)
            .unwrap_or(created_at_ms),
        access_count: v
            .get("access_count")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0),
        recall_count: v
            .get("recall_count")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0),
        last_accessed_ms: v
            .get("last_accessed_ms")
            .and_then(JsonValue::as_i64)
            .unwrap_or(created_at_ms),
        deprecated: v
            .get("deprecated")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false),
        deprecate_reason: opt_str(v, "deprecate_reason"),
        deprecated_at_ms: v.get("deprecated_at_ms").and_then(JsonValue::as_i64),
        valid_from_ms: v
            .get("valid_from_ms")
            .and_then(JsonValue::as_i64)
            .unwrap_or(created_at_ms),
        valid_until_ms: v.get("valid_until_ms").and_then(JsonValue::as_i64),
        caller_valid_until_set: v
            .get("caller_valid_until_set")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false),
        memory_type: v
            .get("memory_type")
            .and_then(JsonValue::as_str)
            .and_then(MemoryType::parse)
            .unwrap_or(MemoryType::Note),
        importance: v
            .get("importance")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.5),
        pinned: v
            .get("pinned")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false),
        room: opt_str(v, "room"),
        slug: opt_str(v, "slug"),
        source: opt_str(v, "source"),
        source_type: v
            .get("source_type")
            .and_then(JsonValue::as_str)
            .and_then(SourceType::parse)
            .unwrap_or(SourceType::Manual),
        author: opt_str(v, "author"),
        author_type: v
            .get("author_type")
            .and_then(JsonValue::as_str)
            .and_then(AuthorType::parse)
            .unwrap_or(AuthorType::Human),
        trust_tier: v
            .get("trust_tier")
            .and_then(JsonValue::as_str)
            .and_then(TrustTier::parse)
            .unwrap_or(TrustTier::Direct),
        source_hash,
        external_ref: opt_str(v, "external_ref"),
        embedding: parse_opt_vec_f32(v.get("embedding")),
    })
}

fn memory_edge_to_json(e: &MemoryEdge) -> JsonValue {
    JsonValue::object(vec![
        ("id", JsonValue::Str(e.id.clone())),
        ("source_id", JsonValue::Str(e.source_id.clone())),
        ("target_id", JsonValue::Str(e.target_id.clone())),
        (
            "edge_type",
            JsonValue::Str(e.edge_type.as_str().to_string()),
        ),
        ("weight", JsonValue::Float(e.weight)),
        ("created_at_ms", JsonValue::Int(e.created_at_ms)),
        ("context", opt_str_json(&e.context)),
    ])
}

fn memory_edge_from_json(v: &JsonValue) -> Result<MemoryEdge, String> {
    let et = v
        .get("edge_type")
        .and_then(JsonValue::as_str)
        .and_then(EdgeType::parse)
        .ok_or_else(|| "invalid memory_edge edge_type".to_string())?;
    Ok(MemoryEdge {
        id: req_str(v, "id")?,
        source_id: req_str(v, "source_id")?,
        target_id: req_str(v, "target_id")?,
        edge_type: et,
        weight: v.get("weight").and_then(JsonValue::as_f64).unwrap_or(1.0),
        created_at_ms: v
            .get("created_at_ms")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0),
        context: opt_str(v, "context"),
    })
}

fn memory_doc_edge_to_json(e: &MemoryDocEdge) -> JsonValue {
    JsonValue::object(vec![
        ("memory_id", JsonValue::Str(e.memory_id.clone())),
        ("doc_id", JsonValue::Str(e.doc_id.clone())),
        ("relation", JsonValue::Str(e.relation.clone())),
        ("created_at_ms", JsonValue::Int(e.created_at_ms)),
    ])
}

fn memory_doc_edge_from_json(v: &JsonValue) -> Result<MemoryDocEdge, String> {
    Ok(MemoryDocEdge {
        memory_id: req_str(v, "memory_id")?,
        doc_id: req_str(v, "doc_id")?,
        relation: req_str(v, "relation")?,
        created_at_ms: v
            .get("created_at_ms")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0),
    })
}

fn memory_graph_edge_to_json(e: &MemoryGraphEdge) -> JsonValue {
    JsonValue::object(vec![
        ("memory_id", JsonValue::Str(e.memory_id.clone())),
        ("atlas_ref", JsonValue::Str(e.atlas_ref.clone())),
        ("relation", JsonValue::Str(e.relation.clone())),
        ("created_at_ms", JsonValue::Int(e.created_at_ms)),
    ])
}

fn memory_graph_edge_from_json(v: &JsonValue) -> Result<MemoryGraphEdge, String> {
    Ok(MemoryGraphEdge {
        memory_id: req_str(v, "memory_id")?,
        atlas_ref: req_str(v, "atlas_ref")?,
        relation: req_str(v, "relation")?,
        created_at_ms: v
            .get("created_at_ms")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0),
    })
}

fn timeline_event_to_json(e: &TimelineEvent) -> JsonValue {
    JsonValue::object(vec![
        ("seq", JsonValue::Int(e.seq as i64)),
        ("ts_ms", JsonValue::Int(e.ts_ms)),
        ("kind", JsonValue::Str(e.kind.clone())),
        ("target_id", JsonValue::Str(e.target_id.clone())),
        ("actor", JsonValue::Str(e.actor.clone())),
        ("detail", JsonValue::Str(e.detail.clone())),
    ])
}

fn timeline_event_from_json(v: &JsonValue) -> Result<TimelineEvent, String> {
    Ok(TimelineEvent {
        seq: v.get("seq").and_then(JsonValue::as_u64).unwrap_or(0),
        ts_ms: v.get("ts_ms").and_then(JsonValue::as_i64).unwrap_or(0),
        kind: req_str(v, "kind")?,
        target_id: req_str(v, "target_id")?,
        actor: v
            .get("actor")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        detail: v
            .get("detail")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
    })
}

fn room_to_json(r: &RoomRecord) -> JsonValue {
    JsonValue::object(vec![
        ("id", JsonValue::Str(r.id.clone())),
        ("name", JsonValue::Str(r.name.clone())),
        ("category", JsonValue::Str(r.category.clone())),
        ("title", JsonValue::Str(r.title.clone())),
        ("description", JsonValue::Str(r.description.clone())),
        (
            "aliases",
            JsonValue::Array(r.aliases.iter().cloned().map(JsonValue::Str).collect()),
        ),
        ("summary_doc_id", opt_str_json(&r.summary_doc_id)),
        ("created_at_ms", JsonValue::Int(r.created_at_ms)),
    ])
}

fn room_from_json(v: &JsonValue) -> Result<RoomRecord, String> {
    Ok(RoomRecord {
        id: req_str(v, "id")?,
        name: req_str(v, "name")?,
        category: v
            .get("category")
            .and_then(JsonValue::as_str)
            .unwrap_or("general")
            .to_string(),
        title: v
            .get("title")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        description: v
            .get("description")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        aliases: parse_str_vec(v.get("aliases")),
        summary_doc_id: opt_str(v, "summary_doc_id"),
        created_at_ms: v
            .get("created_at_ms")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0),
    })
}

fn tombstone_to_json(t: &TombstoneRecord) -> JsonValue {
    JsonValue::object(vec![
        ("hash", JsonValue::Str(t.hash.clone())),
        (
            "canonical_preview",
            JsonValue::Str(t.canonical_preview.clone()),
        ),
        ("reason", JsonValue::Str(t.reason.clone())),
        ("created_at_ms", JsonValue::Int(t.created_at_ms)),
        ("actor", JsonValue::Str(t.actor.clone())),
    ])
}

fn tombstone_from_json(v: &JsonValue) -> Result<TombstoneRecord, String> {
    Ok(TombstoneRecord {
        hash: req_str(v, "hash")?,
        canonical_preview: v
            .get("canonical_preview")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        reason: v
            .get("reason")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        created_at_ms: v
            .get("created_at_ms")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0),
        actor: v
            .get("actor")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
    })
}

fn doc_chunk_to_json(c: &DocChunk) -> JsonValue {
    JsonValue::object(vec![
        ("chunk_idx", JsonValue::Int(c.chunk_idx as i64)),
        ("heading", JsonValue::Str(c.heading.clone())),
        ("text", JsonValue::Str(c.text.clone())),
        ("embedding", opt_vec_f32_json(&c.embedding)),
    ])
}

fn doc_chunk_from_json(v: &JsonValue) -> Result<DocChunk, String> {
    Ok(DocChunk {
        chunk_idx: v.get("chunk_idx").and_then(JsonValue::as_u64).unwrap_or(0) as usize,
        heading: v
            .get("heading")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        text: req_str(v, "text")?,
        embedding: parse_opt_vec_f32(v.get("embedding")),
    })
}

fn document_to_json(d: &DocumentRecord) -> JsonValue {
    JsonValue::object(vec![
        ("id", JsonValue::Str(d.id.clone())),
        ("slug", JsonValue::Str(d.slug.clone())),
        ("path", JsonValue::Str(d.path.clone())),
        ("title", JsonValue::Str(d.title.clone())),
        ("content", JsonValue::Str(d.content.clone())),
        ("content_type", JsonValue::Str(d.content_type.clone())),
        (
            "tags",
            JsonValue::Array(d.tags.iter().cloned().map(JsonValue::Str).collect()),
        ),
        ("room", opt_str_json(&d.room)),
        ("depth", JsonValue::Int(d.depth as i64)),
        ("created_at_ms", JsonValue::Int(d.created_at_ms)),
        ("updated_at_ms", JsonValue::Int(d.updated_at_ms)),
        (
            "chunks",
            JsonValue::Array(d.chunks.iter().map(doc_chunk_to_json).collect()),
        ),
    ])
}

fn document_from_json(v: &JsonValue) -> Result<DocumentRecord, String> {
    let mut chunks = Vec::new();
    if let Some(arr) = v.get("chunks").and_then(JsonValue::as_array) {
        for c in arr {
            chunks.push(doc_chunk_from_json(c)?);
        }
    }
    Ok(DocumentRecord {
        id: req_str(v, "id")?,
        slug: req_str(v, "slug")?,
        path: req_str(v, "path")?,
        title: req_str(v, "title")?,
        content: req_str(v, "content")?,
        content_type: v
            .get("content_type")
            .and_then(JsonValue::as_str)
            .unwrap_or("markdown")
            .to_string(),
        tags: parse_str_vec(v.get("tags")),
        room: opt_str(v, "room"),
        depth: v.get("depth").and_then(JsonValue::as_u64).unwrap_or(0) as usize,
        created_at_ms: v
            .get("created_at_ms")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0),
        updated_at_ms: v
            .get("updated_at_ms")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0),
        chunks,
    })
}

fn skill_version_to_json(sv: &SkillVersion) -> JsonValue {
    JsonValue::object(vec![
        ("version", JsonValue::Int(i64::from(sv.version))),
        ("status", JsonValue::Str(sv.status.clone())),
        ("is_current", JsonValue::Bool(sv.is_current)),
        ("content", JsonValue::Str(sv.content.clone())),
        ("author", JsonValue::Str(sv.author.clone())),
        ("created_at_ms", JsonValue::Int(sv.created_at_ms)),
        ("package_hash", JsonValue::Str(sv.package_hash.clone())),
        (
            "lint_warnings",
            JsonValue::Array(
                sv.lint_warnings
                    .iter()
                    .cloned()
                    .map(JsonValue::Str)
                    .collect(),
            ),
        ),
    ])
}

fn skill_version_from_json(v: &JsonValue) -> Result<SkillVersion, String> {
    Ok(SkillVersion {
        version: v.get("version").and_then(JsonValue::as_u64).unwrap_or(1) as u32,
        status: req_str(v, "status")?,
        is_current: v
            .get("is_current")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false),
        content: req_str(v, "content")?,
        author: v
            .get("author")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        created_at_ms: v
            .get("created_at_ms")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0),
        package_hash: v
            .get("package_hash")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        lint_warnings: parse_str_vec(v.get("lint_warnings")),
    })
}

fn skill_to_json(s: &SkillRecord) -> JsonValue {
    JsonValue::object(vec![
        ("id", JsonValue::Str(s.id.clone())),
        ("name", JsonValue::Str(s.name.clone())),
        ("description", JsonValue::Str(s.description.clone())),
        ("package_hash", JsonValue::Str(s.package_hash.clone())),
        (
            "versions",
            JsonValue::Array(s.versions.iter().map(skill_version_to_json).collect()),
        ),
        ("usage_count", JsonValue::Int(s.usage_count as i64)),
    ])
}

fn skill_from_json(v: &JsonValue) -> Result<SkillRecord, String> {
    let mut versions = Vec::new();
    if let Some(arr) = v.get("versions").and_then(JsonValue::as_array) {
        for sv in arr {
            versions.push(skill_version_from_json(sv)?);
        }
    }
    Ok(SkillRecord {
        id: req_str(v, "id")?,
        name: req_str(v, "name")?,
        description: v
            .get("description")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        package_hash: v
            .get("package_hash")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        versions,
        usage_count: v
            .get("usage_count")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0),
    })
}

fn skill_ledger_to_json(e: &SkillLedgerEntry) -> JsonValue {
    JsonValue::object(vec![
        ("seq", JsonValue::Int(e.seq as i64)),
        ("ts_ms", JsonValue::Int(e.ts_ms)),
        ("skill_id", JsonValue::Str(e.skill_id.clone())),
        ("version", JsonValue::Int(i64::from(e.version))),
        ("action", JsonValue::Str(e.action.clone())),
        ("actor", JsonValue::Str(e.actor.clone())),
        ("package_hash", JsonValue::Str(e.package_hash.clone())),
    ])
}

fn skill_ledger_from_json(v: &JsonValue) -> Result<SkillLedgerEntry, String> {
    Ok(SkillLedgerEntry {
        seq: v.get("seq").and_then(JsonValue::as_u64).unwrap_or(0),
        ts_ms: v.get("ts_ms").and_then(JsonValue::as_i64).unwrap_or(0),
        skill_id: req_str(v, "skill_id")?,
        version: v.get("version").and_then(JsonValue::as_u64).unwrap_or(1) as u32,
        action: req_str(v, "action")?,
        actor: v
            .get("actor")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        package_hash: v
            .get("package_hash")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
    })
}

fn observation_to_json(o: &ObservationRecord) -> JsonValue {
    JsonValue::object(vec![
        ("id", JsonValue::Str(o.id.clone())),
        ("session_id", JsonValue::Str(o.session_id.clone())),
        ("role", JsonValue::Str(o.role.clone())),
        ("content", JsonValue::Str(o.content.clone())),
        ("content_hash", JsonValue::Str(o.content_hash.clone())),
        ("created_at_ms", JsonValue::Int(o.created_at_ms)),
        ("processed", JsonValue::Bool(o.processed)),
        ("lease_until_ms", opt_i64_json(o.lease_until_ms)),
        ("batch_id", opt_str_json(&o.batch_id)),
    ])
}

fn observation_from_json(v: &JsonValue) -> Result<ObservationRecord, String> {
    Ok(ObservationRecord {
        id: req_str(v, "id")?,
        session_id: req_str(v, "session_id")?,
        role: req_str(v, "role")?,
        content: req_str(v, "content")?,
        content_hash: v
            .get("content_hash")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        created_at_ms: v
            .get("created_at_ms")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0),
        processed: v
            .get("processed")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false),
        lease_until_ms: v.get("lease_until_ms").and_then(JsonValue::as_i64),
        batch_id: opt_str(v, "batch_id"),
    })
}

fn maintenance_run_to_json(r: &MaintenanceRun) -> JsonValue {
    JsonValue::object(vec![
        ("run_id", JsonValue::Str(r.run_id.clone())),
        ("started_at_ms", JsonValue::Int(r.started_at_ms)),
        ("completed_at_ms", opt_i64_json(r.completed_at_ms)),
        ("dry_run", JsonValue::Bool(r.dry_run)),
        ("current_phase", JsonValue::Int(i64::from(r.current_phase))),
        (
            "slices_completed",
            JsonValue::Int(i64::from(r.slices_completed)),
        ),
        (
            "notes",
            JsonValue::Array(r.notes.iter().cloned().map(JsonValue::Str).collect()),
        ),
        (
            "pruned_ids",
            JsonValue::Array(r.pruned_ids.iter().cloned().map(JsonValue::Str).collect()),
        ),
    ])
}

fn maintenance_run_from_json(v: &JsonValue) -> Result<MaintenanceRun, String> {
    Ok(MaintenanceRun {
        run_id: req_str(v, "run_id")?,
        started_at_ms: v
            .get("started_at_ms")
            .and_then(JsonValue::as_i64)
            .unwrap_or(0),
        completed_at_ms: v.get("completed_at_ms").and_then(JsonValue::as_i64),
        dry_run: v
            .get("dry_run")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true),
        current_phase: v
            .get("current_phase")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as u8,
        slices_completed: v
            .get("slices_completed")
            .and_then(JsonValue::as_u64)
            .unwrap_or(0) as u32,
        notes: parse_str_vec(v.get("notes")),
        pruned_ids: parse_str_vec(v.get("pruned_ids")),
    })
}

fn federated_ref_to_json(f: &FederatedRef) -> JsonValue {
    JsonValue::object(vec![
        ("id", JsonValue::Str(f.id.clone())),
        ("source_store", JsonValue::Str(f.source_store.clone())),
        ("project", JsonValue::Str(f.project.clone())),
        ("canonical_ref", JsonValue::Str(f.canonical_ref.clone())),
        (
            "authoritative_tool",
            JsonValue::Str(f.authoritative_tool.clone()),
        ),
        ("title", JsonValue::Str(f.title.clone())),
        ("content", JsonValue::Str(f.content.clone())),
        (
            "tags",
            JsonValue::Array(f.tags.iter().cloned().map(JsonValue::Str).collect()),
        ),
        ("mtime_ns", JsonValue::Int(f.mtime_ns as i64)),
        ("size", JsonValue::Int(f.size as i64)),
        ("sha256", JsonValue::Str(f.sha256.clone())),
        ("embedding", opt_vec_f32_json(&f.embedding)),
    ])
}

fn federated_ref_from_json(v: &JsonValue) -> Result<FederatedRef, String> {
    Ok(FederatedRef {
        id: req_str(v, "id")?,
        source_store: req_str(v, "source_store")?,
        project: req_str(v, "project")?,
        canonical_ref: req_str(v, "canonical_ref")?,
        authoritative_tool: req_str(v, "authoritative_tool")?,
        title: v
            .get("title")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        content: req_str(v, "content")?,
        tags: parse_str_vec(v.get("tags")),
        mtime_ns: v.get("mtime_ns").and_then(JsonValue::as_u64).unwrap_or(0),
        size: v.get("size").and_then(JsonValue::as_u64).unwrap_or(0),
        sha256: v
            .get("sha256")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string(),
        embedding: parse_opt_vec_f32(v.get("embedding")),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_home(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!("mnema-store-{tag}-{}", id_hex(8)))
    }

    fn make_memory(id: &str, content: &str) -> MemoryRecord {
        let ts = 1_700_000_000_000i64;
        MemoryRecord {
            id: id.to_string(),
            content: content.to_string(),
            tags: vec!["rust".to_string()],
            metadata: BTreeMap::new(),
            created_at_ms: ts,
            updated_at_ms: ts,
            access_count: 0,
            recall_count: 0,
            last_accessed_ms: ts,
            deprecated: false,
            deprecate_reason: None,
            deprecated_at_ms: None,
            valid_from_ms: ts,
            valid_until_ms: None,
            caller_valid_until_set: false,
            memory_type: MemoryType::Fact,
            importance: 0.7,
            pinned: false,
            room: Some("eng".to_string()),
            slug: None,
            source: Some("test".to_string()),
            source_type: SourceType::Manual,
            author: Some("alice".to_string()),
            author_type: AuthorType::Human,
            trust_tier: TrustTier::Direct,
            source_hash: sha256_hex(content.as_bytes()),
            external_ref: None,
            embedding: Some(vec![0.5, -0.5, 0.5, 0.5]),
        }
    }

    #[test]
    fn wal_commit_torn_tail_recovery_and_compaction() {
        let dir = temp_home("wal");
        {
            let mut store = MnemaStore::open(&dir).unwrap();
            let m1 = make_memory("mem-1", "PostgreSQL uses WAL for durability");
            store.snapshot.memories.insert(m1.id.clone(), m1);
            store
                .commit_frame("remember", &JsonValue::Str("mem-1".to_string()))
                .unwrap();

            let m2 = make_memory("mem-2", "Rust zero unsafe code");
            store.snapshot.memories.insert(m2.id.clone(), m2);
            store
                .commit_frame("remember", &JsonValue::Str("mem-2".to_string()))
                .unwrap();

            assert_eq!(store.wal_frame_count(), 2);
        }

        // Simulate power loss mid-write: append a torn/truncated trailing WAL frame.
        {
            let mut wal = OpenOptions::new()
                .append(true)
                .open(dir.join("state.wal"))
                .unwrap();
            wal.write_all(b"MWAL\x80\x00\x00\x00{\"truncated\":true")
                .unwrap();
        }

        // Verify read-only recovery reports 2 valid committed frames without mutating disk.
        let wal_len_before = fs::metadata(dir.join("state.wal")).unwrap().len();
        assert_eq!(MnemaStore::verify_wal_recovery(&dir).unwrap(), 2);
        assert_eq!(
            fs::metadata(dir.join("state.wal")).unwrap().len(),
            wal_len_before
        );

        // Read-only opener recovers both memories and never creates store.lock.
        let mut ro = MnemaStore::open_readonly(&dir).unwrap();
        assert!(ro.readonly);
        assert!(!dir.join("store.lock").exists());
        assert_eq!(ro.snapshot.memories.len(), 2);
        assert_eq!(
            ro.snapshot.memories["mem-1"].embedding.as_deref(),
            Some(&[0.5, -0.5, 0.5, 0.5][..])
        );
        assert!(ro.commit_frame("x", &JsonValue::Null).is_err());

        // Read-write opener heals torn tail, compacts, and reloads cleanly.
        {
            let mut rw = MnemaStore::open(&dir).unwrap();
            assert_eq!(rw.snapshot.memories.len(), 2);
            assert!(fs::metadata(dir.join("state.wal")).unwrap().len() < wal_len_before);
            rw.compact().unwrap();
            assert_eq!(rw.wal_frame_count(), 0);
            assert!(dir.join("state.snap").exists());
        }

        let reloaded = MnemaStore::open_readonly(&dir).unwrap();
        assert_eq!(reloaded.snapshot.memories.len(), 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn advisory_lock_detects_live_and_hands_off_stale_pid() {
        let dir = temp_home("lock");
        fs::create_dir_all(&dir).unwrap();

        // Live lock in current process blocks a second open.
        {
            let _s1 = MnemaStore::open(&dir).unwrap();
            assert!(dir.join("store.lock").exists());
            assert!(MnemaStore::open(&dir).is_err());
        }
        // Dropped cleanly.
        assert!(!dir.join("store.lock").exists());

        // Plant a stale lock with an impossible dead PID (999_999_999) and verify atomic handoff.
        fs::write(dir.join("store.lock"), "999999999\n1000\nstale\n").unwrap();
        {
            let _s2 = MnemaStore::open(&dir).unwrap();
            let lock_body = fs::read_to_string(dir.join("store.lock")).unwrap();
            assert!(lock_body.starts_with(&std::process::id().to_string()));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn ndjson_export_import_and_backup_age() {
        let dir1 = temp_home("exp1");
        let dir2 = temp_home("exp2");
        let ndjson = {
            let mut s1 = MnemaStore::open(&dir1).unwrap();
            s1.snapshot
                .memories
                .insert("m1".into(), make_memory("m1", "Duplicate content"));
            s1.snapshot
                .memories
                .insert("m2".into(), make_memory("m2", "Duplicate content"));
            s1.record_backup().unwrap();
            let now = s1.snapshot.last_backup_at_ms.unwrap();
            assert_eq!(s1.backup_age_days(now), Some(0));
            assert_eq!(s1.backup_age_days(now + 3 * 86_400_000), Some(3));
            s1.export_ndjson()
        };

        // Import with dedup_content = false preserves BOTH distinct IDs.
        {
            let mut s2 = MnemaStore::open(&dir2).unwrap();
            let count = s2.import_ndjson(&ndjson, false).unwrap();
            assert_eq!(count, 2);
            assert_eq!(s2.snapshot.memories.len(), 2);
        }

        // Import with dedup_content = true drops duplicate content.
        let dir3 = temp_home("exp3");
        {
            let mut s3 = MnemaStore::open(&dir3).unwrap();
            let count = s3.import_ndjson(&ndjson, true).unwrap();
            assert_eq!(count, 1);
            assert_eq!(s3.snapshot.memories.len(), 1);
        }

        let _ = fs::remove_dir_all(&dir1);
        let _ = fs::remove_dir_all(&dir2);
        let _ = fs::remove_dir_all(&dir3);
    }

    #[test]
    fn open_unlocked_per_op_write_lock_and_refresh() {
        let dir = temp_home("unlocked");
        assert!(!dir.exists());

        // Opening two unlocked handles on an absent directory creates nothing and no store.lock.
        let mut s1 = MnemaStore::open_unlocked(&dir).unwrap();
        let mut s2 = MnemaStore::open_unlocked(&dir).unwrap();
        assert!(!dir.exists());
        assert!(!dir.join("store.lock").exists());

        // s1 acquires per-op write lock, writes mem-1, releases lock.
        {
            let (_tok, reloaded) = s1
                .lock_for_write(std::time::Duration::from_secs(2))
                .unwrap();
            assert!(!reloaded);
            assert!(dir.join("store.lock").exists());
            s1.snapshot.memories.insert(
                "mem-1".into(),
                make_memory("mem-1", "First concurrent item"),
            );
            s1.commit_frame("remember", &JsonValue::Null).unwrap();
        }
        assert!(!dir.join("store.lock").exists());

        // s2 observes the write via refresh_if_changed.
        assert!(s2.refresh_if_changed().unwrap());
        assert!(s2.snapshot.memories.contains_key("mem-1"));
        assert!(!s2.refresh_if_changed().unwrap());

        // Append torn bytes to WAL and verify s2 heals them on lock_for_write.
        {
            let mut f = OpenOptions::new()
                .append(true)
                .open(dir.join("state.wal"))
                .unwrap();
            f.write_all(b"MWAL\x10\x00\x00\x00torn").unwrap();
        }
        {
            let (_tok, reloaded) = s2
                .lock_for_write(std::time::Duration::from_secs(2))
                .unwrap();
            assert!(reloaded);
            s2.snapshot.memories.insert(
                "mem-2".into(),
                make_memory("mem-2", "Second concurrent item"),
            );
            s2.commit_frame("remember", &JsonValue::Null).unwrap();
        }
        assert!(!dir.join("store.lock").exists());

        // s1 reloads both items on its next lock_for_write.
        {
            let (_tok, reloaded) = s1
                .lock_for_write(std::time::Duration::from_secs(2))
                .unwrap();
            assert!(reloaded);
            assert_eq!(s1.snapshot.memories.len(), 2);
            assert!(s1.snapshot.memories.contains_key("mem-1"));
            assert!(s1.snapshot.memories.contains_key("mem-2"));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn lock_retry_matches_windows_os_errors_and_names_mnema_serve_pid() {
        assert!(is_retryable_lock_error(
            "transient store.lock contention: Access is denied. (os error 5)"
        ));
        assert!(is_retryable_lock_error(
            "failed to create store.lock: The process cannot access the file (os error 32)"
        ));
        assert!(is_transient_only_lock_error(
            "transient store.lock contention: os error 5"
        ));
        assert!(!is_transient_only_lock_error(
            "store '/tmp/x' is locked by active PID 9999"
        ));

        let dir = std::env::temp_dir().join(format!("mnema-serve-lock-msg-{}", id_hex(8)));
        fs::create_dir_all(&dir).expect("create temp dir");
        let _serve = MnemaStore::open_with_role(&dir, "mnema-serve").expect("serve open");
        let mut writer = MnemaStore::open_unlocked(&dir).expect("open unlocked");
        let err = match writer.lock_for_write(std::time::Duration::from_millis(30)) {
            Ok(_) => panic!("must fail while mnema-serve holds lock"),
            Err(e) => e,
        };
        let my_pid = std::process::id().to_string();
        assert!(
            err.contains("mnema-serve"),
            "error must name mnema-serve, got: {err}"
        );
        assert!(
            err.contains(&my_pid),
            "error must name holding PID {my_pid}, got: {err}"
        );
        drop(_serve);
        let _ = fs::remove_dir_all(&dir);
    }
}
