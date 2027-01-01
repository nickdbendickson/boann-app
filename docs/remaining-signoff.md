# Three things still to do by hand

Item 1 is done and stays here for its figures. The 0.7.0 app runs without the rest. Each one needs a person, a certificate, or a change
inside Boann. Nothing in this repository holds a signing key. Do not commit a certificate,
a `.p12`, a `.p8`, or a password.

The files named below are already in the repository.

## 1. Ponded water soaking in on the quadtree (done)

"Run-on" is Green-Ampt infiltration of water that is already standing on the ground, not
only of rain as it falls. In the app it is Water, Losses, Green-Ampt, "Ponded water soaks
in too". The case writes `runon = true`.

It runs on the uniform grid (acc, fv, fv2, dg2, nit) and, from Boann 14.14.0, on the quadtree
(acc and fv). The check in `boann_app/checks.py` stops it on the quadtree only when the Boann in
use is older than 14.14.1. 14.14.0 ran it too, but without the warning described below.

### What to expect on coarse cells

A coarse cell stores one water level over many fine cells. Boann pours that water onto the
lowest fine cells first, soaks each at its own depth, and takes the volume back off the one
level. The volume check closes, but the amount that soaks in is not the uniform grid's.

It can be less or more, at every tolerance the app offers. Ponded water soaked in on two small
valleys (600 x 960 m, 4 m cells, Screen setting, soil at 20% wetness, Boann 14.15.1), in m3:

| Study | Solver | Uniform | 10 cm | 25 cm | 50 cm |
|---|---|---|---|---|---|
| Rain, 40 mm/h for half an hour, silt loam | acc | 695 | 695 | 594 | 469 |
| Rain, the same | fv | 635 | 635 | 583 | 513 |
| Dam breach, 60 m3/s peak, sand, flatter valley | acc | 16497 | 17283 | 18230 | 18230 |
| Dam breach, the same | fv | 14424 | 15132 | 15235 | 15000 |

In the breach runs some cells peaked more than 5 cm lower than on the uniform grid and others
more than 5 cm higher (68 and 93 of 36,000 cells on acc at 25 cm). Part of that is the coarser
flow, not the run-on. These are two examples, not bounds: when the depths matter, compare with
a uniform-grid run.

Boann has its own warning, in the run log and the report, for coarse cells whose soil differs
inside the cell or that were only partly dry at the start. The app writes one soil and a dry
start, so its studies do not set that warning off: none of the runs above did. No warning from
Boann does not mean the quadtree and the uniform grid agree. The app's own check says so
before the run.

## 2. DG2 sign-off

### What it is

DG2 is Boann's discontinuous Galerkin solver (`solver` `dg2` in Advanced). Up to Boann 11
its reconstruction had to be rewritten clean-room. Boann 12.0.0 did that rewrite. The copy
in this app was checked at Boann 13.1.0, at DG2 engine version 0.4.0. Since then DG2 has
gained, in order: FREE-edge reconstruction (Boann 14.0.0), culverts and bridges (14.4.0),
breaklines (14.5.0), Wu eddy viscosity and depth-varying n with ice (14.6.0, both off by
default), rainfall (14.8.0), weirs, roads, gates and pumps (14.9.0), p-adaptivity (14.15.0,
off by default), a GPU wet-window fix (14.16.4), a breakline weir coefficient (14.17.0, off
by default), a point-inflow time-step rule (15.0.1), rain kept on deep water (16.0.0),
optional single or double precision (16.1.0), a water-level edge inflow cap (16.1.7), draws
held to what a cell shared by culverts or pumps has, sides that are FREE on some cells only,
breaches that cut the breakline over them, and eddy viscosity that stops at levees and shut
gates (17.0.0), a high water level that comes in against fast outflow (17.0.1), and a
FREE-edge outflow floor that stops at the wave speed (17.0.5) —
see `CHANGELOG.md` and Boann's version log in `vendor/boann/boann/hydro/version.py`. FREE
edges, the GPU wet-window fix, the point-inflow rule, rain on deep water, the water-level edge
rules, the 17.0.0 fixes and the 17.0.5 FREE-edge floor move existing results; the rest are
new-input-only or off by default.
That later work has not been through the same check. `docs/dg2-signoff-technical-record.md`
is a technical characterization of the 13.1.0 → 14.11.3 delta, prepared to support (not
replace) the sign-off below; DG2 has changed further since that record.

Until someone signs that off, public builds leave DG2 out. A public build is a `v*` tag,
a hand run of the bundle workflow with "public" ticked, and every pull-request build.
The unit tests still run DG2 from `vendor/boann`. A hand run with "public" left unticked
can still build a bundle that contains it, for the people doing the check.

The strip never edits `vendor/boann`. It edits the copy inside the build:

- `tools/strip_dg2.py` removes `engine_dg2.py`, `kernels_dg2.metal`, `cpu_kernels_dg2.cpp`,
  any prebuilt DG2 library, and DG2 names re-exported from `boann/__init__.py`. It writes
  `NO_DG2.txt` and fails the build if a DG2-named file is left behind.
- `tools/build_bundle.py --no-dg2` and `tools/build_qgis_plugin.py --no-dg2` call that strip.
- `.github/workflows/bundle.yml` and `.github/workflows/qgis-plugin.yml` pass `--no-dg2`
  for tags, pull requests, and a hand run with public ticked.

The solver sources to read for the sign-off are:

- `vendor/boann/boann/hydro/engine_dg2.py`
- `vendor/boann/boann/hydro/cpu_kernels_dg2.cpp`
- `vendor/boann/boann/hydro/kernels_dg2.metal`

### How to run a private build that still has DG2

On a machine with a C++ compiler, from this repository:

```
python tools/build_bundle.py --out dist
```

Do not pass `--no-dg2`. The zip or tarball in `dist/` lists `dg2` in the solver menu.
The same for the plugin:

```
python tools/build_qgis_plugin.py --out dist
```

On GitHub: Actions, bundle, Run workflow, leave "Public build" unticked. That artifact
is the one to review. A tag build always strips DG2, so do not use the release zips for
this check.

The tests that exercise DG2 without packaging it:

```
python tests/run_tests.py
```

`tests/run_tests.py` includes `NoDg2Tests`, which checks that the strip removes DG2 and
that a newly added DG2 file would fail the strip.

### What is needed to sign it off

A person who did not write the post-13.1.0 DG2 changes reads the three files above
against the 12.0.0 clean-room rewrite and records, in the repository:

- that the features added since 13.1.0 — FREE edges, culverts, bridges, breaklines, Wu eddy
  viscosity, depth-varying n with ice, rainfall, weirs/roads/gates/pumps, and the later DG2
  work through Boann 17.1.6 (p-adaptivity, the GPU wet-window fix, breakline weir
  coefficients, the point-inflow time-step rule, rain kept on deep water, optional
  precision, the water-level edge rules, shared culvert and pump draws, partly FREE sides,
  breaches through breaklines, eddy viscosity at levees and gates, the FREE-edge
  outflow floor, dry-cell shortcuts, CPU row sharing, one CPU thread team per batch of steps, and the
  Windows 4/3-power shortcut) — are the same clean-room code, or
- what was rewritten and where.

`docs/dg2-signoff-technical-record.md` sets this out per feature and leaves a concrete
checklist for the signer: eight routines annotated in-code as byte-for-byte ports of the FV1
kernels, to diff against `kernels_fv.metal` and confirm the `test_metalflood` /
`test_boann_structure` guards (`mf_zfind`, `mf_crest`, `mf_crest_cap`, `mf_villemonte`,
`mf_series_ro`, `mf_structure`, `mf_bridge_cap`, `mf_pump`); three own-DG2-code items to
review for provenance directly (Wu eddy viscosity — the highest risk, citing Collecutt, Gao
& Syme 2020; depth-varying n/ice; and the culvert modal f-scaling); and the FREE-edge
reconstruction, which needs a numerical-equivalence review because it moves existing results.

After that record is in `CHANGELOG.md` and the README section "Public builds leave DG2
out" is updated, remove `--no-dg2` from tag builds in `bundle.yml` and `qgis-plugin.yml`
(the `PUBLIC` line). Pull-request artifacts can keep the strip if the license decision
is separate from the technical check. The README says not to publish the bundles under
an open licence before the sign-off.

No certificate and no extra file. The three DG2 sources are the files to review.

## 3. Mac signing and notarization

### What it is

The Mac bundles (`Boann.app` for Apple silicon and for Intel) are signed and notarized
only when the GitHub repository has six Actions secrets. Without them the workflow still
builds the app. macOS then asks the user to right-click the app and choose Open the first
time, because the app is unsigned.

Signing uses a Developer ID Application certificate. Notarization sends that signed app
to Apple and staples the ticket so it opens offline. Both steps are already in
`tools/build_bundle.py` (`sign_mac`, `notarize_mac`) and in `.github/workflows/bundle.yml`
(the step "Signing certificate"). The hardened-runtime entitlements are the `ENTITLEMENTS`
string in `tools/build_bundle.py`: library validation is off because Python loads Boann's
kernels with ctypes, and unsigned executable memory is allowed for the same reason.

The workflow maps secrets to environment variables:

| GitHub secret | Becomes | What it is |
|---|---|---|
| `MACOS_CERT_P12` | a temporary `.p12` | Developer ID Application certificate and private key, exported as PKCS#12, then base64 |
| `MACOS_CERT_PASSWORD` | the import password | password of that `.p12` |
| `MACOS_SIGN_ID` | `BOANN_SIGN_ID` | the identity string, for example `Developer ID Application: Name (TEAMID)` |
| `MACOS_NOTARY_KEY` | `BOANN_NOTARY_KEY` | the App Store Connect API key, the `.p8` file, base64 |
| `MACOS_NOTARY_KEY_ID` | `BOANN_NOTARY_KEY_ID` | that key's ID |
| `MACOS_NOTARY_ISSUER` | `BOANN_NOTARY_ISSUER` | the issuer ID (the team API issuer, a UUID) |

If `MACOS_CERT_P12` or `MACOS_SIGN_ID` is missing, the Mac job prints
"No signing secrets: the Mac app is built unsigned" and continues. Notarization runs
only when the three notary values are set as well.

### How to run it

1. Enrol in the Apple Developer Program. The certificate type is Developer ID Application,
   not Mac App Store or Apple Development.
2. Create the certificate, install it in Keychain Access on a Mac, and export the
   certificate and its private key as a `.p12`. Choose a password.
3. Base64 the `.p12` with no line breaks. On a Mac:
   `base64 -i Boann.p12 | tr -d '\n'`
   Put that single line in the secret `MACOS_CERT_P12`. Put the export password in
   `MACOS_CERT_PASSWORD`.
4. Put the identity name in `MACOS_SIGN_ID`. It must match Keychain exactly, including
   the team id in parentheses. `security find-identity -v -p codesigning` prints it.
5. In App Store Connect, Users and Access, Integrations, App Store Connect API, create a
   key that can notarize (Developer role is enough). Download the `.p8` once. Apple does
   not offer it again. Base64 it the same way into `MACOS_NOTARY_KEY`. The key id and the
   issuer id go in `MACOS_NOTARY_KEY_ID` and `MACOS_NOTARY_ISSUER`.
6. GitHub, this repository, Settings, Secrets and variables, Actions, New repository secret.
   Create the six names above. They are repository secrets, not in the git history.
7. Build. Either push a version tag (`git tag v0.7.0 && git push origin v0.7.0`), which
   also publishes the GitHub Release, or Actions, bundle, Run workflow. The Mac jobs
   sign when the secrets are present.

To sign one app on a Mac without GitHub, after `python tools/build_bundle.py --out dist`
has produced `Boann.app`:

```
export BOANN_SIGN_ID="Developer ID Application: Name (TEAMID)"
export BOANN_NOTARY_KEY=/path/to/AuthKey_XXXX.p8
export BOANN_NOTARY_KEY_ID=XXXXXXXXXX
export BOANN_NOTARY_ISSUER=00000000-0000-0000-0000-000000000000
```

`build_bundle.py` reads those variables itself when it is run on a Mac. A build that
already finished unsigned is signed by running the same script again with the variables
set; it rebuilds the app and then calls `codesign` and `notarytool`.

Check a signed app:

```
codesign --verify --deep --strict --verbose=2 Boann.app
spctl --assess --type execute --verbose Boann.app
```

### What is needed

An Apple Developer Program membership, a Mac to export the `.p12` (the GitHub runner
imports it; you do not need a Mac runner of your own beyond that export), and the six
secrets. This repository does not contain the certificate or the `.p8`. Do not add them.
The workflow file and `tools/build_bundle.py` are the files that perform the signing.

## 4. A signed Windows installer

### What it is

The Windows artifact today is a zip, not an installer. `tools/build_bundle.py` on Windows
writes a folder and `Boann.bat`. The bat starts the bundled Python with `python -m boann_app`.
The zip is not Authenticode-signed. Windows SmartScreen asks once, then remembers the choice.

A signed installer is two separate jobs:

1. Sign the executables and the installer with an Authenticode certificate, so SmartScreen
   and reputation see a known publisher.
2. Wrap the folder in an installer (Install, Uninstall, a Start menu shortcut) instead of
   a zip the person unpacks.

The installer script and the signing step are now in the repository — `tools/boann.iss`
(Inno Setup) and the "Signed Windows installer" step in `.github/workflows/bundle.yml`.
Only the certificate is missing, and it must not be committed. See "What is needed" below.

### How to run the unsigned bundle today

From a checkout on Windows, with a C++ compiler GitHub's Windows runner already has
(MinGW; the workflow adds `C:\mingw64\bin` when `g++` is missing):

```
python tools/build_bundle.py --out dist
```

Or download the Windows zip from the GitHub Release created by a `v*` tag (the
`release` job in `.github/workflows/bundle.yml`). Unzip and double-click `Boann.bat`.

A public tag build passes `--no-dg2`. A hand run of the workflow with "Public build"
left unticked keeps DG2. See section 2.

### What is needed for a signed installer

- A code-signing certificate from a public CA, standard or EV. EV builds reputation
  faster with SmartScreen. The certificate is a `.pfx` (PKCS#12) and a password. Buy it
  in the publisher's legal name. It is not in this repository and must not be committed.
- The Windows SDK `signtool.exe`.
- An installer tool. Inno Setup is enough for this layout: one folder, `Boann.bat` as
  the shortcut target, uninstall removes the folder. WiX is the other usual choice.

Sign every executable and DLL the bundle runs, then sign the installer. A typical
`signtool` line, after the bundle exists:

```
signtool sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 /f Boann.pfx /p PASSWORD dist\Boann\python\python.exe
```

Repeat for the other `.exe` and `.dll` files under the bundle, then build the installer
and sign the setup `.exe` with the same command. The timestamp server is what keeps the
signature valid after the certificate expires. Use your CA's timestamp URL if it is not
DigiCert.

Store `Boann.pfx` and its password as GitHub Actions secrets (`WINDOWS_CERT_PFX`, the
`.pfx` base64-encoded, and `WINDOWS_CERT_PASSWORD`) the same way as the Mac `.p12`. The
bundle workflow now reads those names: the step "Signed Windows installer" on
`windows-latest` (after the build, before `actions/upload-artifact`) decodes the `.pfx`,
signs every `.exe` / `.dll` / `.pyd` in the bundle with `signtool`, builds the installer
from `tools/boann.iss` with Inno Setup, signs the setup `.exe`, and uploads it; the
`release` job attaches it to the tagged Release. When the secret is absent — today, and on
every pull request — the step is a no-op and the zip stays the only artifact, so nothing
changes until the certificate is added.

What is left to a person: enrol for the certificate, create the two secrets, and run a tag
or a hand build to produce the first signed installer. Set `AppPublisher` in `boann.iss`
(or pass `/DAppPublisher="Legal Name"`) to the certificate's legal name for SmartScreen
reputation, and set `TIMESTAMP_URL` on the workflow step if the CA is not DigiCert. The
certificate is not in this repository and must not be committed. `tools/boann.iss` can also
be run by hand to build an unsigned installer:

```
iscc /DMyAppVersion=0.7.0 /DSourceDir=dist\Boann-0.7.0-windows-x64 /DOutputDir=dist tools\boann.iss
```

It has not been built on a Windows runner yet (no certificate here to exercise the signed
path), so the first tag or hand build with the secrets set is also its first real run.
