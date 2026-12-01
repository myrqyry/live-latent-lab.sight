# OBS source type IDs

All registered source and filter types use the permanent `lll.sight.` namespace.
The displayed label and persistent source type ID are separate OBS properties.
Choose the permanent namespaced ID at initial implementation, including
experimental types, before public distribution. This cleanup deliberately
registers no legacy aliases. Internal procedure names, signal protocols and
C/C++ symbols are not source type IDs.

Before publishing a new source or filter, test actual libobs registration:
`tests/verify-source-namespace.sh MODULE DATA_DIR MINIMUM_TYPES`.
Update consumers and test fixtures in sibling plugins when changing an ID.
