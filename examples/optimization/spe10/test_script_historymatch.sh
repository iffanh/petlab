# Generate the "historical" data to match against, from the held-out truth
# realization. --case-numbers is required here, not just a nice-to-have:
# SPE10's truth parameters are IncrementalArray (PERMX_100.INC etc.), and
# create-ensemble's default case numbers (1..Ne) would look for a
# nonexistent PERMX_1.INC instead.
petlab create-ensemble data/SPE10_CLRM/SPE10_CLRM_Truth.json --case-numbers 100
petlab run /usr/bin/flow simulations/studies/SPE10_CLRM_Truth.json
petlab extract simulations/studies/SPE10_CLRM_Truth.json

petlab create-ensemble data/SPE10_CLRM/SPE10_CLRM_Prior.json
petlab run /usr/bin/flow simulations/studies/SPE10_CLRM_Prior.json
petlab extract simulations/studies/SPE10_CLRM_Prior.json

petlab historymatch simulations/studies/SPE10_CLRM_Prior.json
