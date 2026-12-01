# Bug classes and the property tests that guard them

This file lists the bugs we fixed in the past (from git history, merged PRs and closed
issues) and says which randomized rule in `tests/test_property_invariants.py` keeps each one
from coming back. Some fixes were docs, CI, UI or notebook-only; they are listed but do not
have a property test, with the reason.

Run the tests:

```bash
pytest -q tests/test_property_invariants.py                     # default: 50 cases per rule
STRESS_EXAMPLES=200 pytest -q tests/test_property_invariants.py # longer local run
STRESS_SEED=123 pytest -q tests/test_property_invariants.py     # other random seed
```

Each failure message names the rule, the case index and the seed, so it can be replayed.

## Code bugs with a property test

| Source | Bug class | Rule that must always hold | Test |
|---|---|---|---|
| PR #147, commit 8d25689 | stereo token weight only matched a bare '@' (30 bracket tokens unweighted) | tokenize round-trips; every '@', '/' or '\' token gets the stereo weight and no other token does | `test_tokenizer_round_trips_and_weights_every_chirality_token` |
| PR #115 | malformed SMILES tokenized with characters lost | tokenize raises or keeps every character; decode of any ids never crashes | `test_tokenizer_never_silently_drops_characters_from_garbage` |
| PR #115, #143 | scoring depends on atom order or salts | every random writing and salt form scores as the same molecule | `test_scoring_is_invariant_to_how_a_molecule_is_written` |
| commit cee33cd, #143 / PR #146 | stereoisomers slip past the leakage gate | stereoisomers share `leakage_key[:14]`; the full key keeps stereo | `test_leakage_key_prefix_ignores_stereo_and_full_key_keeps_it` |
| PR #23 groups, #143 | train/test leakage through stereoisomers or writings | `assign_split` depends only on the stereo-free constitution; bad fractions raise | `test_split_assignment_keeps_stereoisomers_and_writings_together` |
| commit cee33cd, #137 / PR #141 | mirror/categorize breaking on pseudo-atoms or mixing stereo classes | mirror is an involution; categorize classes are consistent | `test_mirror_is_an_involution_and_categorize_is_consistent` |
| #57, #63, #68, #142 | stereo subsets and oversampling pick the wrong rows | `has_stereo_label` agrees with RDKit; oversampling counts are exact | `test_has_stereo_label_agrees_with_rdkit` |
| #144, #138, commit cee33cd | rotation conventions drift; fp16 rotation errors | quarter turns equal `torch.rot90` exactly; odd quarter turns of non-square batches raise ValueError | `test_rotate_images_matches_rot90_exactly_at_quarter_turns` |
| commit 0e54446, commit 7a90d7f | resume replays or skips samples | resumed sampler equals the uninterrupted stream | `test_resumable_sampler_resume_equals_uninterrupted_stream` |
| #142 / PR #146 | padding corrupts targets or CIP labels | real tokens are a prefix; pads are pad_id or -100 | `test_collate_pads_without_touching_real_tokens` |
| #142, #144 / PR #146 | stereo head trained with no target signal; false C4 claim | head(rot90(x)) == rot90(head(x)) also after SGD steps; every parameter gets gradient | `test_stereo_head_is_c4_equivariant_and_gets_gradient_from_targets` |
| commit cee33cd | path traversal in manifest names | `_safe_name` is never empty, '.', '..' or outside [A-Za-z0-9._-] | `test_safe_name_never_allows_path_traversal` |
| commit 1999173, #143 | excluded eval molecules or shared blocks enter training | splits share no connectivity block; exclusions never appear; small pools fail loudly | `test_compose_splits_are_disjoint_and_respect_exclusions` |

## Fixes without a property test (and why)

| Source | What was fixed | Why no property test |
|---|---|---|
| PR #13 | scripts/ import clash with mace-torch | import path, not a code rule |
| PR #28 | decoder K/V cache | needs real files, devices or services; left to the regression tests added with the fix |
| PR #37, PR #38, PR #44, #36, #43 | Windows escnn import guards | platform import order, not a numeric rule |
| commit 46e5e1c | escnn sampled-basis device drift on export | needs escnn export round-trip on a real export, not a pure function |
| commit 05886b6 | DataLoader worker shard-read race | needs forked workers on real shards, not a pure function |
| commit 211e65c | invalid embeddings and relaxed conformers | needs real files, devices or services; left to the regression tests added with the fix |
| commit a8542d3 | .gitignore anchoring | repo config |
| PR #54 / #53, PR #117, PR #127 / #123 | UI, site and browser 3D lab fixes | UI and JavaScript |
| PR #74 / #70 | Colab notebooks cloning deleted branches | notebook config, not a code rule |
| PR #116, PR #118, PR #119 | HTTP streaming, scripts, doc links, CI actions | scripts and CI |
| PR #124 / #120 | extxyz backslash corruption, dummy-atom guards | needs real files, devices or services; left to the regression tests added with the fix |
| PR #125 / #121, PR #126 / #122 | fp16/int8 dtype wiring, eval_keys wiring, shard PNG names | needs real files, devices or services; left to the regression tests added with the fix |
| PR #136, PR #141 (#139, #140) | workbench arm lookup, MolScribe dev-test, pure-wheels CI | tooling and CI |
| #145 | pure-torch export filename and workbench panel | needs real files, devices or services; left to the regression tests added with the fix |

## Findings from the fuzzer

1. Fixed: `rotate_images` crashed with an opaque tensor-size RuntimeError on an odd quarter
   turn (90 or 270 deg) of a non-square batch. It now raises a clear ValueError. Square
   batches, which are all real inputs, are unchanged.
2. Documented, not changed: for P/S acids with a mobile H, RDKit keeps different stereo
   tags, so exact match says "different", but the InChIKeys are the same because InChI
   treats the H as mobile. Example pair:

   ```text
   CCO[P@](C)(=O)O
   CCO[P@@](C)(=O)O
   ```

   The test allows only this case. Exact match and InChIKey match can therefore disagree on
   these molecules.
