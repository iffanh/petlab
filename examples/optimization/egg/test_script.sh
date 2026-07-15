petlab create-ensemble data/Egg/Egg_CLRM_Prior.json
petlab run /usr/bin/flow simulations/studies/Egg_CLRM_Prior.json
petlab extract simulations/studies/Egg_CLRM_Prior.json
petlab optimize /usr/bin/flow simulations/studies/Egg_CLRM_Prior.json
