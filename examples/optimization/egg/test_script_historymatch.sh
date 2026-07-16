# Generate the "historical" data to match against, from the held-out truth
# realization (Egg realization 100, --case-numbers overrides create-ensemble's
# default 1..Ne so this doesn't accidentally use prior member #1 instead).
petlab create-ensemble data/Egg/Egg_CLRM_Truth.json --case-numbers 100
petlab run /usr/bin/flow simulations/studies/Egg_CLRM_Truth.json
petlab extract simulations/studies/Egg_CLRM_Truth.json

petlab create-ensemble data/Egg/Egg_CLRM_Prior.json
petlab run /usr/bin/flow simulations/studies/Egg_CLRM_Prior.json
petlab extract simulations/studies/Egg_CLRM_Prior.json

petlab historymatch simulations/studies/Egg_CLRM_Prior.json
