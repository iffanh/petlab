petlab create-ensemble data/SPE10_CLRM/SPE10_CLRM_Prior.json
petlab run /usr/bin/flow simulations/studies/SPE10_CLRM_Prior.json
petlab extract simulations/studies/SPE10_CLRM_Prior.json
petlab optimize /usr/bin/flow simulations/studies/SPE10_CLRM_Prior.json
