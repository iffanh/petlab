petlab create-ensemble data/SPE1_Ensemble/SPE1_CLRM_Prior.json
petlab run /usr/bin/flow simulations/studies/SPE1_CLRM_Prior.json
petlab extract simulations/studies/SPE1_CLRM_Prior.json
petlab optimize /usr/bin/flow simulations/studies/SPE1_CLRM_Prior.json
