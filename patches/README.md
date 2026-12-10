# Patches against Omega

Patches here are applied on top of upstream Omega at the commit pinned in `../pins.env`
(`scripts/00_fetch_omega.sh` with `APPLY_PATCH=1`). They are plain `git diff` output, so they can
also be applied by hand with `git apply`.

**There are no patches yet.** Every result in `../results/` was measured on unmodified Omega
(profiling and tests) or on standalone re-implementations of its kernels (`../studies/`). The
end-to-end speedups quoted in `../README.md` are projections from those two pieces, not
measurements of a patched `omega.exe`.

Planned (not started): a patch that adds an `OMEGA_ENABLE_XPMATH` CMake option (default OFF) and a
float-float TEOS-10 path for the three EOS kernels in `src/ocn/Eos.{h,cpp}`, keeping all storage in
double. To regenerate it from a working checkout:

```bash
cd "$OMEGA_SRC"
git switch -c xpmath-eos
# ... edit ...
git diff "$OMEGA_SHA" > "$REPO_ROOT/patches/0001-xpmath-eos.patch"
```
