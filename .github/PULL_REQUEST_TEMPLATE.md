## Summary

- What changed and why:

## Verification

- [ ] `mise run check:local` passed
- [ ] `mise run test` passed
- [ ] `mise run test:acceptance` passed
- [ ] `mise run check:test-diff` passed (>= 90% diff branch coverage, zero test weakening)
- [ ] If YAML checks changed: `agia checks validate` passed and calibration used `--split calibration` only (zero test-split leakage)
- [ ] If API routes/models changed: `openapi.json` updated and snapshot test passed
