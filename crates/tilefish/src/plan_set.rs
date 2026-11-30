//! A plan set: several launch plans exported to one directory with **one manifest** (`docs/en/plan-schema-1.md`, section 15).
//!
//! Python's `tilefish.runtime.export([g1, g2, ...], directory)` writes one `manifest.json` for all the plans (each binary once, whichever plans launch
//! it), `<graph>.plan.json` per graph and the index `plans.json`, which lists the digest of every plan and has a digest of its own (`set_digest`). A
//! port of `read_plan_set`, `validate_set` and `set_digest` of `python/src/tilefish/_plan.py`. [`PlanSet::load`] reads the index with its pin, loads
//! and verifies the manifest once (pinned to the index's `manifest_digest`), and [`PlanSet::plan`] loads one plan with the digest the index lists as
//! its pin and the set's manifest: one pin covers every plan, their manifest and every binary, and the plans share the manifest's loaded modules.
//!
//! [`PlanSet::instantiate`] puts plans of the set on **one arena they share** ([`SharedArena`], section 15.1 of the document): a host that runs
//! them one at a time pays for the largest of their arenas, not for each, and every launch and replay of any of them is ordered with the others.
//!
//! **Start-up.** A set verified in this process is verified once: a second [`PlanSet::load`] of the same set digest, while a clone of the first
//! one's manifest is alive, takes that manifest (its cubins verified then, its modules and GEMMs loaded since) and reads only the index.
//! [`PlanSet::plans`] loads many plans on several threads, and [`PlanSet::instantiate`] loads and instantiates its plans on several threads (the
//! binaries and GEMMs themselves are loaded on one: the driver's and cuBLASLt's loads do not get faster on threads).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};

use cudarc::driver::CudaStream;
use serde_json::Value;

use crate::conv::{CachedConv, ConvEntry};
use crate::elf::sha256_hex;
use crate::error::{Error, Result};
use crate::gemm::CachedGemm;
use crate::json::{canonical, parse_strict, type_name};
use crate::kernel::{Arch, Cached, Kernel};
use crate::launch_plan::{LaunchPlan, StepKind};
use crate::library::LibraryEntry;
use crate::manifest::{
    Entry, KernelKey, MANIFEST_NAME, Manifest, Pin, PreloadedEntries, StemIndex, is_arch, is_digest, is_ident,
};
use crate::par;
use crate::plan_run::{PlanRun, SharedArena};

/// The `schema` of a plan set's index.
pub const PLAN_SET_SCHEMA: &str = "tilefish.plan-set.v1";
/// The index of a plan set, next to its `manifest.json`.
pub const PLAN_SET_NAME: &str = "plans.json";
const SET_DIGEST_TAG: &[u8] = b"tilefish.plan-set-digest.v1\0";
const SET_KEYS: [&str; 6] = ["schema", "tilefish", "arch", "manifest_digest", "plans", "set_digest"];
const MAX_PLANS: usize = 1 << 16;
const MAX_SET_BYTES: u64 = 1 << 28;

/// The file of the plan of graph `graph` in the directory of a plan set: `<graph>.plan.json`.
pub fn plan_file_name(graph: &str) -> String {
    format!("{graph}.plan.json")
}

/// Python's `set_digest`: `sha256(b"tilefish.plan-set-digest.v1\0" + canonical_json(doc without "set_digest" and "tilefish"))`, lowercase hex.
pub fn plan_set_digest(doc: &Value) -> String {
    let body = match doc {
        Value::Object(map) => Value::Object(
            map.iter()
                .filter(|(k, _)| k.as_str() != "set_digest" && k.as_str() != "tilefish")
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect(),
        ),
        other => other.clone(),
    };
    let mut bytes = SET_DIGEST_TAG.to_vec();
    bytes.extend_from_slice(canonical(&body).as_bytes());
    sha256_hex(&bytes)
}

/// The manifests of the plan sets verified in this process, by set digest, held weakly (a set that nothing holds any more is verified again
/// when it is loaded next). Each set has a slot of its own, whose lock a second load of the set waits on while the first one verifies it.
type Slot = Arc<Mutex<Option<WeakManifest>>>;
static VERIFIED: Mutex<Vec<(String, Slot)>> = Mutex::new(Vec::new());

/// A verified [`Manifest`], held weakly: everything a clone shares (its entries and the modules, GEMMs and convolutions loaded from them).
#[derive(Debug)]
struct WeakManifest {
    digest: String,
    entries: Weak<Vec<Entry>>,
    library: Weak<Vec<LibraryEntry>>,
    convs: Weak<Vec<ConvEntry>>,
    entry_index: Weak<StemIndex>,
    library_index: Weak<StemIndex>,
    conv_index: Weak<StemIndex>,
    kernels: Weak<Mutex<HashMap<KernelKey, Cached>>>,
    gemms: Weak<Mutex<HashMap<(usize, usize), CachedGemm>>>,
    conv_cache: Weak<Mutex<HashMap<(usize, usize), CachedConv>>>,
}

impl WeakManifest {
    fn of(m: &Manifest) -> Self {
        Self {
            digest: m.digest.clone(),
            entries: Arc::downgrade(&m.entries),
            library: Arc::downgrade(&m.library),
            convs: Arc::downgrade(&m.convs),
            entry_index: Arc::downgrade(&m.entry_index),
            library_index: Arc::downgrade(&m.library_index),
            conv_index: Arc::downgrade(&m.conv_index),
            kernels: Arc::downgrade(&m.kernels),
            gemms: Arc::downgrade(&m.gemms),
            conv_cache: Arc::downgrade(&m.conv_cache),
        }
    }

    /// The manifest again, with `label` (where this load found it), when a clone of it is still alive somewhere.
    fn upgrade(&self, label: &str) -> Option<Manifest> {
        Some(Manifest {
            label: label.to_owned(),
            digest: self.digest.clone(),
            entries: self.entries.upgrade()?,
            library: self.library.upgrade()?,
            convs: self.convs.upgrade()?,
            entry_index: self.entry_index.upgrade()?,
            library_index: self.library_index.upgrade()?,
            conv_index: self.conv_index.upgrade()?,
            kernels: self.kernels.upgrade()?,
            gemms: self.gemms.upgrade()?,
            conv_cache: self.conv_cache.upgrade()?,
            sm_partition: None,
        })
    }
}

/// The manifest of the plan set of digest `set_digest`, whose index names the manifest of digest `manifest_digest`: the one this process
/// verified already, while any clone of it is alive (a set digest covers its manifest's digest, which covers every file's), else `load()`.
///
/// So the second and later loads of one set in a process (one per worker, say) read no cubin and digest nothing but the index, and share the
/// first one's loaded modules and GEMMs; two loads of one set at the same time verify it once (the second waits for the first). What a later load
/// gets is exactly the content the pin names, verified when it was first read, whatever the files in the directory are now.
fn verified(
    set_digest: &str,
    manifest_digest: &str,
    label: &str,
    load: impl FnOnce() -> Result<Manifest>,
) -> Result<Manifest> {
    let slot = {
        let mut all = VERIFIED.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        // forget the sets nothing holds and no load is waiting for
        all.retain(|(_, slot)| {
            Arc::strong_count(slot) > 1
                || slot.try_lock().is_ok_and(|held| held.as_ref().is_some_and(|w| w.entries.strong_count() > 0))
        });
        match all.iter().find(|(d, _)| d == set_digest) {
            Some((_, slot)) => Arc::clone(slot),
            None => {
                let slot: Slot = Arc::new(Mutex::new(None));
                all.push((set_digest.to_owned(), Arc::clone(&slot)));
                slot
            }
        }
    };
    let mut held = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(m) = held.as_ref().and_then(|w| w.upgrade(label)).filter(|m| m.digest == manifest_digest) {
        return Ok(m);
    }
    let m = load()?;
    *held = Some(WeakManifest::of(&m));
    Ok(m)
}

fn bad(message: impl Into<String>) -> Error {
    let message = message.into();
    let text: String = message.chars().take(1000).collect();
    Error::Plan(format!("plans.json: {text}"))
}

/// The plans of one directory over one manifest, verified against the pin of the set. Cheap to clone the plans it loads (they share its manifest).
#[derive(Debug, Clone)]
pub struct PlanSet {
    directory: PathBuf,
    digest: String,
    version: String,
    arch: String,
    plans: Vec<(String, String)>,
    manifest: Manifest,
}

impl PlanSet {
    /// Read `<directory>/plans.json` and the manifest next to it (`docs/en/plan-schema-1.md`, section 15).
    ///
    /// `pin` is the trust anchor: [`Pin::Digest`] with the set's digest (what Python's export returned, `PlanSet.digest`), and an index with any
    /// other content is refused; or [`Pin::TrustDirectory`]. Either way the index's own `set_digest` must be its digest, every rule of the index must
    /// hold, and the manifest is loaded with the index's `manifest_digest` as its pin (every cubin verified). The plans are read by [`PlanSet::plan`].
    /// The set of an **instrumented** export (`docs/en/instrument.md`) is refused: load it with [`PlanSet::load_instrumented`].
    pub fn load(directory: impl AsRef<Path>, pin: Pin<'_>) -> Result<Self> {
        Self::load_variant(directory.as_ref(), pin, false)
    }

    /// [`PlanSet::load`] of the set of an **instrumented** export (`docs/en/instrument.md`), its manifest loaded with
    /// [`Manifest::load_instrumented`]; its plans are run with [`LaunchPlan::instantiate_probed`] to collect their probes.
    pub fn load_instrumented(directory: impl AsRef<Path>, pin: Pin<'_>) -> Result<Self> {
        Self::load_variant(directory.as_ref(), pin, true)
    }

    fn load_variant(directory: &Path, pin: Pin<'_>, instrumented: bool) -> Result<Self> {
        let directory = directory.to_owned();
        let file = directory.join(PLAN_SET_NAME);
        let label = file.display().to_string();
        if let Pin::Digest(d) = pin
            && !is_digest(d)
        {
            return Err(Error::BadPin(d.to_owned()));
        }
        let io = |source| Error::Io { path: label.clone(), source };
        let meta = std::fs::symlink_metadata(&file).map_err(io)?;
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(Error::Plan(format!(
                "{label:?} is not a regular file (or is a symbolic link); refusing to read it"
            )));
        }
        if meta.len() > MAX_SET_BYTES {
            return Err(Error::Plan(format!(
                "the plan set {label:?} is {} bytes, more than the {MAX_SET_BYTES} it may have",
                meta.len()
            )));
        }
        let bytes = std::fs::read(&file).map_err(|source| Error::Io { path: label.clone(), source })?;
        let text = std::str::from_utf8(&bytes)
            .map_err(|e| Error::Plan(format!("cannot read the plan set {label:?}: it is not UTF-8 text: {e}")))?;
        let doc =
            parse_strict(text).map_err(|e| Error::Plan(format!("the plan set {label:?} is not valid JSON: {e}")))?;
        if doc.get("schema").and_then(Value::as_str) != Some(PLAN_SET_SCHEMA) {
            return Err(Error::Plan(format!("{label:?} is not a tilefish plan set of schema {PLAN_SET_SCHEMA:?}")));
        }
        let found = plan_set_digest(&doc);
        if let Pin::Digest(pinned) = pin
            && found != pinned
        {
            return Err(Error::PlanPinMismatch { path: label, found, pinned: pinned.to_owned() });
        }
        if doc.get("set_digest").and_then(Value::as_str) != Some(found.as_str()) {
            return Err(Error::Plan(format!(
                "the plan set in {label:?} was edited: its set_digest does not say its content's digest {found}"
            )));
        }
        let Value::Object(map) = &doc else {
            return Err(bad(format!("the document must be an object, got {}", type_name(&doc))));
        };
        let missing: Vec<&str> = SET_KEYS.iter().copied().filter(|k| !map.contains_key(*k)).collect();
        let mut unknown: Vec<&str> = map.keys().map(String::as_str).filter(|k| !SET_KEYS.contains(k)).collect();
        unknown.sort_unstable();
        if !missing.is_empty() || !unknown.is_empty() {
            return Err(bad(format!(
                "the document must have exactly the fields {SET_KEYS:?}; missing {missing:?}; unknown {unknown:?}"
            )));
        }
        let Some(version) = map["tilefish"].as_str() else { return Err(bad("tilefish must be a string")) };
        let arch = match map["arch"].as_str() {
            Some(a) if is_arch(a) => a.to_owned(),
            _ => return Err(bad(format!("arch must look like 'sm_103', got {}", map["arch"]))),
        };
        let manifest_digest = match map["manifest_digest"].as_str() {
            Some(d) if is_digest(d) => d.to_owned(),
            _ => return Err(bad("manifest_digest must be 64 lowercase hex digits (a sha256)")),
        };
        let plans = match &map["plans"] {
            Value::Object(p) if !p.is_empty() && p.len() <= MAX_PLANS => p,
            _ => {
                return Err(bad(format!(
                    "plans must be a non-empty object of at most {MAX_PLANS} graph names to plan digests"
                )));
            }
        };
        let mut listed = Vec::with_capacity(plans.len());
        for (name, digest) in plans {
            match digest.as_str() {
                Some(d) if is_ident(name) && is_digest(d) => listed.push((name.clone(), d.to_owned())),
                _ => {
                    return Err(bad(format!(
                        "plans maps graph names (identifiers) to plan digests (64 lowercase hex digits), got {name:?}: {digest}"
                    )));
                }
            }
        }
        let label = directory.display().to_string();
        let loaded = verified(&found, &manifest_digest, &label, || {
            Manifest::load_instrumented(directory.join(MANIFEST_NAME), Pin::Digest(&manifest_digest))
        });
        let manifest = match loaded {
            // (verified once per set and served from then on: whichever load verified it, an instrumented one is refused here unless asked for)
            Ok(m) if m.is_instrumented() && !instrumented => {
                return Err(Error::Manifest(format!(
                    "the manifest of the plan set in {label:?} is an instrumented export (its kernels record probes: docs/en/instrument.md), a \
                     diagnostic variant: load the set with PlanSet::load_instrumented to collect its probes, and run the production export \
                     everywhere else"
                )));
            }
            Ok(m) => m,
            Err(Error::PinMismatch { directory, found, pinned }) => {
                return Err(bad(format!(
                    "the plan set was built against the manifest with digest {pinned}, but the manifest in {directory:?} has digest {found}"
                )));
            }
            Err(other) => return Err(other),
        };
        Ok(Self { directory, digest: found, version: version.to_owned(), arch, plans: listed, manifest })
    }

    /// Load the plan of graph `name` (`<directory>/<name>.plan.json`) with the digest the index lists as its pin and the set's manifest
    /// ([`LaunchPlan::load_with_manifest`]): refused when the index lists no such graph, or the file is not the plan it lists.
    pub fn plan(&self, name: &str) -> Result<LaunchPlan> {
        let Some(digest) = self.plan_digest(name) else {
            let names: Vec<&str> = self.names().collect();
            return Err(Error::Plan(format!("the plan set lists no plan of graph '{name}'; it has {names:?}")));
        };
        let plan = LaunchPlan::load_with_manifest(
            self.directory.join(plan_file_name(name)),
            &self.manifest,
            Pin::Digest(digest),
        )?;
        if plan.graph() != name {
            return Err(Error::Plan(format!("the file of graph '{name}' is the plan of graph '{}'", plan.graph())));
        }
        Ok(plan)
    }

    /// The plans of graphs `names`, each as [`PlanSet::plan`] loads it, in the order of `names`, loaded on several threads (at most 8, and the
    /// machine's parallelism): what a host that runs many plans of a set loads at start-up. The error is the one [`PlanSet::plan`] gives for the
    /// first name, in the order of `names`, that it refuses.
    pub fn plans(&self, names: &[&str]) -> Result<Vec<LaunchPlan>> {
        par::map(names, |name| self.plan(name))
    }

    /// The digest of the set (`set_digest`): what a pin is compared with.
    pub fn digest(&self) -> &str {
        &self.digest
    }

    /// The version of tilefish that wrote the index (informative: not digested).
    pub fn version(&self) -> &str {
        &self.version
    }

    /// The architecture the plans are for.
    pub fn arch(&self) -> &str {
        &self.arch
    }

    /// The names of the graphs of the set, in code point order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.plans.iter().map(|(n, _)| n.as_str())
    }

    /// The digest the index lists for the plan of graph `name`.
    pub fn plan_digest(&self, name: &str) -> Option<&str> {
        self.plans.iter().find(|(n, _)| n == name).map(|(_, d)| d.as_str())
    }

    /// The manifest of every plan of the set, loaded and verified once.
    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    /// A clone of this plan set configured for an SM partition (`Manifest::with_sm_partition`), e.g. `Some(u64::from(gctx.sm_count()))` for
    /// a [`crate::GreenContext`]. Every plan loaded via [`PlanSet::plan`] / [`PlanSet::plans`] or instantiated via [`PlanSet::instantiate`]
    /// inherits this SM partition.
    pub fn with_sm_partition(&self, sms: Option<u64>) -> Self {
        Self { manifest: self.manifest.with_sm_partition(sms), ..self.clone() }
    }

    /// The SM partition configured on this plan set's manifest, if any.
    pub fn sm_partition(&self) -> Option<u64> {
        self.manifest.sm_partition()
    }

    /// The plans of graphs `names`, each loaded once ([`PlanSet::plan`]); refused for no name, a name given twice or one the set does not
    /// list.
    fn plans_named(&self, names: &[&str]) -> Result<Vec<LaunchPlan>> {
        if names.is_empty() {
            return Err(Error::Launch(
                "name the plans of the set that share the arena (all of them: set.names().collect::<Vec<_>>())"
                    .to_owned(),
            ));
        }
        // loaded on several threads, then refused as a loop over the names would: at the first name that is given again or does not load
        let loaded = par::map(names, |name| Ok(self.plan(name)))?;
        let mut plans: Vec<LaunchPlan> = Vec::with_capacity(names.len());
        for (i, (name, plan)) in names.iter().zip(loaded).enumerate() {
            if names[..i].contains(name) {
                return Err(Error::Launch(format!(
                    "a shared arena has each plan once: the plan of graph '{name}' is given twice"
                )));
            }
            plans.push(plan?);
        }
        Ok(plans)
    }

    /// The bytes of the arena the plans of graphs `names` share ([`SharedArena::bytes_for`]: the largest of their `arena_bytes`; each plan keeps
    /// its own offsets from the arena's first byte). Needs no GPU.
    pub fn shared_arena_bytes(&self, names: &[&str]) -> Result<u64> {
        let plans = self.plans_named(names)?;
        SharedArena::bytes_for(&plans.iter().collect::<Vec<_>>())
    }

    /// Instantiate the plans of graphs `names` on **one arena they share** (`docs/en/plan-schema-1.md`, section 15.1): a [`SharedArena`] of the
    /// largest of their arenas, allocated on `stream`, and every plan instantiated on it for every bucket combination
    /// ([`LaunchPlan::instantiate_all_in`]). A host that runs them one at a time (a request's stage A, then B, then C) pays for one arena, not
    /// one per plan: every launch and replay of any of them is ordered with those of the others, so none run concurrently, and nothing in the
    /// arena outlives a launch (a value a later plan reads is a returned value of the earlier one, in a tensor of the caller's).
    ///
    /// The host's part of the start-up runs on several threads (at most 8, and the machine's parallelism): the plans are loaded ([`PlanSet::plans`])
    /// and instantiated on threads, and in between every binary, GEMM and convolution they launch is loaded once, on this thread (the driver's and
    /// cuBLASLt's loads do not get faster on threads: measured on a B300, 1022 GEMMs took 98 to 112 ms on one thread and 113 to 140 ms on eight). A
    /// refusal is the one a loop over the names would give first (a plan that does not load, then an entry that does not load, in the order the
    /// plans launch them, then a plan that does not instantiate).
    pub fn instantiate(&self, stream: &Arc<CudaStream>, names: &[&str]) -> Result<SetRun> {
        let plans = self.plans_named(names)?;
        let arena = SharedArena::new(stream, &plans.iter().collect::<Vec<_>>())?;
        // held until every plan is instantiated: the caches hold what they loaded weakly
        let loaded = self.load_entries(&arena, &plans)?;
        let runs = par::map(&plans, |plan| plan.instantiate_all_in(&arena))?;
        drop(loaded);
        Ok(SetRun { arena, runs: plans.iter().map(|p| p.graph().to_owned()).zip(runs).collect() })
    }

    /// Every entry `plans` launch, each once, loaded in the arena's context (the manifest's caches then have them, and the instantiations on
    /// threads find them loaded); library entries (GEMMs and convolutions) are batch-loaded and canary-verified together in one pass.
    fn load_entries(&self, arena: &SharedArena, plans: &[LaunchPlan]) -> Result<LoadedSet> {
        let ctx = arena.context();
        let arch = Arch::of_context(ctx)?;
        let mut seen_kernels = std::collections::HashSet::new();
        let mut seen_library = std::collections::HashSet::new();
        let mut kernel_stems: Vec<&str> = Vec::new();
        let mut library_stems: Vec<&str> = Vec::new();
        for plan in plans {
            for step in plan.buckets().iter().flat_map(|b| &b.steps) {
                match step.kind {
                    StepKind::Copy | StepKind::Memset => {}
                    StepKind::Kernel => {
                        if seen_kernels.insert(step.entry.as_str()) {
                            kernel_stems.push(step.entry.as_str());
                        }
                    }
                    StepKind::Library => {
                        if seen_library.insert(step.entry.as_str()) {
                            library_stems.push(step.entry.as_str());
                        }
                    }
                }
            }
        }
        let m = &self.manifest;
        let library = m.preload_library_entries_retained(ctx, &library_stems)?;
        let kernels: Vec<Kernel> = kernel_stems
            .iter()
            .map(|&stem| {
                let k = m.kernel(ctx, stem, &[], arch)?;
                k.ensure_loaded()?;
                Ok(k)
            })
            .collect::<Result<_>>()?;
        Ok(LoadedSet { _kernels: kernels, _library: library })
    }
}

/// All entries loaded ahead of the instantiations of a set, held alive in the manifest's weak caches until they are made.
struct LoadedSet {
    _kernels: Vec<Kernel>,
    _library: PreloadedEntries,
}

impl PlanSet {}

/// Plans of a set instantiated on one [`SharedArena`] ([`PlanSet::instantiate`]): a [`PlanRun`] per plan, every one on the same arena. Cheap
/// to clone (the clones share the instantiations and the arena).
#[derive(Debug, Clone)]
pub struct SetRun {
    arena: SharedArena,
    runs: Vec<(String, PlanRun)>,
}

impl SetRun {
    /// The instantiation of the plan of graph `graph`, on the shared arena: launch it, capture it, bind its weights as any [`PlanRun`].
    pub fn run(&self, graph: &str) -> Result<&PlanRun> {
        self.runs.iter().find(|(g, _)| g == graph).map(|(_, r)| r).ok_or_else(|| {
            let names: Vec<&str> = self.names().collect();
            Error::Launch(format!(
                "the plan of graph '{graph}' is not one of this shared arena; its plans are {names:?}"
            ))
        })
    }

    /// The graphs of the plans, in the order they were given.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.runs.iter().map(|(g, _)| g.as_str())
    }

    /// The arena the plans share.
    pub fn arena(&self) -> &SharedArena {
        &self.arena
    }
}
