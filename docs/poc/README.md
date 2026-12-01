# Trial record (`docs/poc/`)

Everything in this directory is a frozen disposable proof record. It is not product code and it is not instructions to load.

Do not import or merge `poc/` into product paths. Build rebuilds the production implementation cleanly from the accepted LLD. If a line here disagrees with the LLD, the LLD wins. Nothing in this directory is a plugin entry point.

The throwaway Trial harnesses were retired after PoC completion so the shipped plugin directory stays Rule-9 clean.

Findings from the run that produced this record are in `poc.md`.
