# DG2 technical review (vendored Boann 13.1.0 → 14.11.3)

*A technical characterization to support the DG2 clean-room sign-off in `docs/remaining-signoff.md` §2. Produced by reading the three DG2 source files; corrections from an adversarial re-read are folded in. Line numbers are within the `13.1.0→14.11.3` diff of each file unless named otherwise. The app now vendors Boann 17.0.11; DG2 has changed further since 14.11.3 (see `engine_dg2.py`), and this record does not cover that later work.*

## Scope and the hard limit

Baseline: Boann **13.1.0** (boann-app commit `2d801d3`, the last copy checked clean). Current: vendored **14.11.3** (`BOANN.lock`: `boann 14.11.3 334e553`). DG2's source last changed at the Boann 14.11.0 vendoring (`62029d9`); 14.11.1–.3 did not touch the DG2 files.

Three files read:
- `engine_dg2.py` — diff is the VERSION log + wiring only; **no algorithmic change**.
- `cpu_kernels_dg2.cpp` — dispatch wiring only: adds `k_ndep_dg2` (guarded by `p.ndep`) and `k_viscn/viscf/visca_dg2` (guarded by `visc`).
- `kernels_dg2.metal` — **the substance: ~1026 new lines**.

**Hard limit:** provenance — who wrote the code and what they referenced — cannot be established by reading code. This record says what each change does, maps it to a user feature, and surfaces provenance *signals*. **It is not a clean-room attestation.** It is the material a human signer (who did not author the changes) uses to make one. Nothing here is certified; the signer's action list is in the last section.

## What changed, by feature

| Feature | DG2 code added | What it does | Claimed provenance | Signal |
|---|---|---|---|---|
| **FREE edges** (VERSION 0.5.0 / Boann 14.0.0) | `mf_free_und` rewritten (new sig L660), `mf_dg2_free_edge` NEW (L739), `free` mask threaded into `mf_dg2_srm_x/_y`, `mf_edge_face` gains `zin`; wired in `k_faces_dg2` x-branch L862 / y-branch L962 | Solves a FREE domain-edge face like an interior face against a ghost on falling ground; `mf_free_und` now floors Manning normal-depth outflow by **min(surface fall, bed fall)** to the inward cell, killing a self-feeding drain. **The ONLY change in the whole delta that moves existing results** — everything else is new-input-only. | Comments say "as FV1"; the modal-ghost reconstruction is a DG2-specific adaptation, not a byte copy | clean-reconstruction-consistent, **results-moving → needs the closest numerical-equivalence review** |
| **Culverts** (`Params.n_culv`, was `pad2`) | `MF_CBLK=24`, `mf_cbase/mf_ctail` (L116), `mf_ctab` (L124), `mf_patch_eta/depth_dg2` (L151+), `mf_culvert_clear` (L177), `mf_culverts_dg2` (L227); `k_begin` L617-629, `k_cont` inlet f-scaling L990, `k_tseed` L1193+ | Plans each culvert once/step at the predictor: HDS-5 rating table (bilinear in Q² on sqrt-spaced axes), equalisation cap, relaxation τ, sticky blockage, per-step water cap. Inlet scales both depth slopes + six discharge modes by f = sh0/(sh0−srcterm); outlet mass-only into the element average. | Comments: follows FV1 `mf_culverts`; the modal f-scaling is DG2-specific | **NEEDS-HUMAN-REVIEW** (modal f-scaling cannot be an FV1 port) |
| **Bridges** (`Params.n_bface`/`bbase`, formerly reserved) | `mf_bface` (L405), `struct BF` (L421), `mf_bridge_cap` (L426), `mf_bdrag` (L488); `k_faces` cap x L837/y L937, `k_cont` implicit pier drag L1001-1024 | Interior bridge-face flux cap (sluice/orifice blend over `MF_BSWITCH`, pressurised-deck overflow), hydrostatic push into both average and slope bed terms; pier drag Cd·β′·\|u\|·hu/(4dx) solved implicitly on every mode. | `mf_bridge_cap`: "byte-for-byte copy" of FV1 (L388-389) | matches-claimed-FV1-port (unverifiable from code) |
| **Breaklines** (`Params.n_zface`/`zbase`, formerly reserved) | `mf_zfind` (L328), `mf_crest` Audusse (L348), `mf_crest_cap` (L362, `MF_CREST_C 1.7046` L360, `MF_CREST_M 0.67`); `k_faces` crest branch x L785/L817, y L890/L920 | A crest face above both beds is reconstructed on the crest as a step (Audusse face depths), HLLC with element-average velocities, then broad-crest overflow cap with submergence reduction above 0.67 of upstream head; crest bed terms **replace** srm terms for both the average and slope equations. | Comment: `mf_zfind`/`mf_crest`/`mf_crest_cap` "byte-for-byte copies of FV1's (test_metalflood guards it)" (L311-312) | matches-claimed-FV1-port (unverifiable; crest constant note below) |
| **Eddy viscosity** (`Params.visc3d`/`visc2d`, was pad) | `MF_VISC_H`/`mf_visc_wet`, `k_viscn_dg2` (L1059), `mf_visc_face`, `k_viscf_dg2` (L1119), `k_visca_dg2` (L1166); dispatch cpu-diff L17-21/L37-41 | Wu closure: ν_t=√(ν2D²+ν3D²), ν3D=C3D·lm·U*, ν2D=C2D·lm²·\|S2D\|, mixing length=depth (capped near dry); central viscous flux capped at dx²/(8dt)·min-depth; momentum-conserving, mass untouched, once per SSP-RK2 step. **Off by default.** | Comment cites **Collecutt, Gao & Syme (2020, River Flow 2020, Eq. 9)** (L1033) — literature, not an FV1 port; **no FV1 original exists** | **NEEDS-HUMAN-REVIEW** (highest provenance risk — new DG2 code) |
| **Depth-varying n / ice** (`Params.ndep`, was pad) | `mf_ndep_n` (L702, constant `1.5874011f`=2^(2/3) L708), `k_ndep_dg2` (L713); dispatch cpu-diff L9/L29 | At the predictor only, writes each curve cell's n² from a piecewise-linear n(depth) curve (5 grids); under ice applies Belokon-Sabaneev composite of bed-n and ice-n × 2^(2/3). **Sole kernel that writes `n2`**; one-step friction lag. **Off by default.** | Params comment implies shared FV1/DG2 (`roughness.py`/`ice.py`); DG2 wiring is clean reconstruction | **NEEDS-HUMAN-REVIEW** (composite constant + `n2` write/aliasing) |
| **Rainfall** (`Params.rain`, was pad4; `S_RAIN`/`S_RAIND`) | `k_begin` sampling L631-636, `k_cont` element-average add L980-987, `k_tgrow` wet-all L1219-1220 | One grid-wide rate (m/s) sampled at step start, held through both RK2 stages like a point source; added to each valid cell's **element average only** (slope moments 0). rain==2 scales by per-cell loss share `n2[nx*ny+i]`. Dry-tile skip disabled under rain. A no-rain deck is unchanged. | Comment: "FV1's rule" (L30); element-average projection is a clean, documented DG2 reconstruction | clean-reconstruction-consistent |
| **Structures** (weirs/roads/gates) + **pumps** | `MF_SBLK`, `mf_villemonte` (L519), `mf_series_ro` (L528), `mf_structure` (L548); `k_faces` sface x L788/y L893. **Pumps:** `mf_pump` (L197) via `mf_culverts_dg2` (L256) — the **culvert** link, not the structure face | Structure-face law reconstructed on the sill via `mf_crest`: broad-crest × Villemonte submergence, with gate limit when the opening (a time series via `mf_series_ro`) binds; CFL-bounded jet into both equations' bed terms; closed gate = wall. Pump: hysteretic on/off, lift→flow table. | Comments: the `MF_SBLK`…end-of-`mf_structure` block "byte-for-byte copy of FV1's (test_boann_structure guards it)" (L507); `mf_pump` "byte for byte" (L225) | matches-claimed-FV1-port (unverifiable); **pumps are on the culvert path, not the structure face** |

## Items for the human signer to confirm

### A. Own DG2 code — cannot be an FV1 port; review provenance directly (3)

1. **Eddy viscosity (highest risk).** `k_viscn_dg2` (L1059), `k_viscf_dg2` (L1119), `k_visca_dg2` (L1166), `mf_visc_wet`/`mf_visc_face`, dispatch cpu-diff L17-21/L37-41. Code says it runs "on DG2 only" and cites **Collecutt, Gao & Syme (2020, River Flow 2020, Eq. 9)** (L1033). Own constants (1/6 Manning exponent L1083; 1/8 stability cap L1116). Confirm the cited paper is public (not internal), and review these kernels' provenance directly. Off by default.
2. **Depth-varying n / ice.** `mf_ndep_n` (L702), `k_ndep_dg2` (L713), dispatch cpu-diff L9/L29. Composite constant `1.5874011f` = 2^(2/3) = 1.587401052 (correctly rounded, L708). This is the **only kernel that writes `n2`** (all others read-only) and adds a one-step friction lag — note the changed `n2` semantics when `ndep≠0` when checking buffer aliasing. Off by default.
3. **Culvert modal f-scaling.** `k_cont` L990-998 scales both depth slopes and all six discharge modes by f = sh0/(sh0−srcterm). The rate math may follow FV1 `mf_culverts`, but this Galerkin projection onto DG2's modal state has no FV1 equivalent to copy.

### B. Byte-for-byte "FV1 port" claims — diff each against current FV1 kernels, and confirm the named guard tests enforce byte-equality (**8 routines**)

Diff against `kernels_fv.metal` / `kernels_acc9.metal`:
- **Breaklines, "test_metalflood guards it"** (L311-312): `mf_zfind` (L328), `mf_crest` (L348), `mf_crest_cap` (L362).
- **Structures, "test_boann_structure guards it"** (L507, covering the whole `MF_SBLK`…end-of-`mf_structure` span): `mf_villemonte` (L519), `mf_series_ro` (L528), `mf_structure` (L548).
- **Bridges** (L388-389): `mf_bridge_cap` (L426).
- **Pumps** (L225): `mf_pump` (L197).

*(An earlier draft undercounted this as 5 — it dropped `mf_zfind` and `mf_series_ro`, which both sit inside explicit byte-for-byte comment spans.)*

### C. Constants / nuances to pin down

- **`MF_CREST_C = 1.7046f` (L360) bakes in g = 9.81** and `mf_crest_cap` takes **no g argument** (sig L362). Note `(2/3)^1.5·√9.81 = 1.70496`, so the literal implies a weir Cd ≈ 0.9998, not exactly 1 — confirm FV1's value is identical and that no deck can set a different g (else the crest cap would not track g). Same for Villemonte `0.385f` (L523), `MF_SLIN 0.95f`, `MF_SSWITCH 0.05f`, `MF_BSWITCH 0.05f`.
- **Pump/culvert state-word aliasing** (correctness nuance inside the claimed-port `mf_culverts` logic, not a provenance signal): `cw[s_st+6u]` is used both as the culvert sticky-blockage flag (L250/L253) and as the pump run flag (via `mf_pump(..., cw+s_st)` → `stw[6]`, L200/L205). For a pump link (`hd[16]<0`) whose blockage trigger `hd[23]` is satisfied, the blockage branch runs first and could pre-set word 6. Worth a look when diffing the pump/culvert state block against FV1.

### D. Absence of counter-signals (not a guarantee)

No licence headers, copyright, author tags, SPDX markers, URLs, "proprietary/confidential" strings, or references to any third-party engine appear in any current source. The only new struct is `BF`; every other new routine reuses pre-existing DG2 infrastructure (`mf_srm`, `mf_hllc`, `mf_froude`, `mf_vel/mf_pvel`, `mf_minmod`, `mf_series`, `SRM`/`DS`/`F3`). The `n_bface`/`n_zface`/`bbase`/`zbase` fields existed at 13.1.0 as reserved placeholders and are now wired up — a reserved-then-activated pattern consistent with planned work, not a sudden graft. This is the *absence* of counter-signals, not proof of provenance.

## Doc / CHANGELOG reconciliation (corrections to make)

The code implements **all eight** features. Both documents undercount, each differently:

- **`CHANGELOG.md` (14.11.1 note, ~L35)** names only "DG2 rainfall and structures" (2 of 8) — the culverts/bridges/breaklines in that sentence are attributed to FV2 and sub-grid FV, not DG2. It omits culverts, bridges, breaklines, eddy-viscosity, depth-varying-n/ice, and FREE edges for DG2. The actual 14.11.3 entry (L34) updates the DG2 feature list nowhere. → Expand the DG2 line to the full set.
- **`docs/remaining-signoff.md` (L70-71, L127-129)** lists "rainfall, structures, culverts, bridges and breaklines" (5 of 8). It omits **eddy-viscosity** and **depth-varying-n/ice** (both in code and in the `engine_dg2.py` VERSION log 0.8.0 / Boann 14.6.0) and **FREE edges**. → Add these three to the "What is needed to sign it off" list before a complete attestation.
- **Neither document mentions the FREE-edge change** (VERSION 0.5.0 / Boann 14.0.0) — the single most sign-off-critical item, because it is the only change in the delta that **moves existing results**. → Add it to both, with the closest numerical-equivalence review.

Minor internal-consistency notes:
- **Version-date drift:** culverts/bridges dated "Boann 14.1.0" in Params comments vs "14.4.0, first numbered 14.1.0" in the VERSION log (reconciled); **breaklines** dated DG2 14.4.0 in code comments (Params, L308 header) vs Boann 14.5.0 in VERSION log 0.7.0 — normalize in the record.
- **Pumps** are on the culvert link (`mf_culverts_dg2`), though the VERSION log 0.10.0 bundles them under "structurefile"; attribute to the culvert path.

## Suggested CHANGELOG record (maintainer to finalize)

> **DG2 clean-room sign-off (vendored Boann 14.11.3, baseline 13.1.0 / commit `2d801d3`).** The vendored DG2 solver added eight feature areas since the last clean check: FREE-edge reconstruction (Boann 14.0.0 — the only result-moving change), culverts, bridges, breaklines, weirs/roads/gates/pumps, Wu eddy viscosity, depth-varying Manning n with ice cover, and rainfall (~1026 new Metal lines in `kernels_dg2.metal`, plus guarded dispatch in `cpu_kernels_dg2.cpp`; `engine_dg2.py` changed only its version log). A reviewer who did not author the changes read all three files and recorded, per feature, what each change does and its provenance signal (see `docs/dg2-signoff-technical-record.md`). The crest/structure/bridge-cap/pump/series laws are annotated in-code as byte-for-byte ports of the FV1 kernels; the eight claimed routines were diffed against `kernels_fv.metal` and confirmed under `test_metalflood` / `test_boann_structure` **[signer to confirm]**. The FREE-edge rework, eddy viscosity (new DG2 code from Collecutt, Gao & Syme 2020), depth-varying-n/ice, and the culvert modal f-scaling are own DG2 code and were reviewed for independent provenance **[signer to confirm]**. Eddy viscosity and depth-varying-n/ice are off by default. On the strength of that review the vendored DG2 delta 13.1.0 → 14.11.3 is attested clean-room.
>
> *Remove the **[signer to confirm]** markers only after the eight byte-for-byte diffs and the three own-code reviews are done.*
