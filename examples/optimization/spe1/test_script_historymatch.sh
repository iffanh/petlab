# Generate the "historical" data to match against, from the held-out truth
# realization. --case-numbers doesn't actually change anything here (SPE1's
# truth uses Constant-type parameters, which ignore the case number), but
# is kept for consistency with the Egg/SPE10 versions of this script.
petlab create-ensemble data/SPE1_Ensemble/SPE1_CLRM_Truth.json --case-numbers 100
petlab run /usr/bin/flow simulations/studies/SPE1_CLRM_Truth.json
petlab extract simulations/studies/SPE1_CLRM_Truth.json

petlab create-ensemble data/SPE1_Ensemble/SPE1_CLRM_Prior.json
petlab run /usr/bin/flow simulations/studies/SPE1_CLRM_Prior.json
petlab extract simulations/studies/SPE1_CLRM_Prior.json

petlab historymatch simulations/studies/SPE1_CLRM_Prior.json
