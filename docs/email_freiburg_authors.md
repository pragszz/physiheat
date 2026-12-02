# Draft email to the HTC-NN authors (to be sent by the team, not automatically)

**To:** Ferdinand Briegel (corresponding author, Chair of Environmental Meteorology, University of Freiburg),
address as printed on the GMD paper: ferdinand.briegel@meteo.uni-freiburg.de
**Cc (optional):** Simon Schrodi (Schrodi et al. 2023, tree-planting repository)
**Subject:** Student project reproducing the HTC-NN Tmrt U-Net: request for SOLWEIG outputs and DEM

---

Dear Dr Briegel,

We are three MSc AI students at Plaksha University, India (Soham, Pragya and Neeti). For our deep learning course
project we are reproducing the Tmrt U-Net from Briegel et al. (2023, Urban Climate) / HTC-NN (2024, GMD) and the
follow-up by Schrodi et al. (2023), and testing whether physics-guided changes improve it, before transferring the
models to Delhi.

Thank you for publishing the HTC-NN code and data on Zenodo (7974307, 7974472). We have the spatial inputs and the
hourly forcing working. Three things are not in the public archive, and we would be very grateful for any of them:

1. **The SOLWEIG Tmrt outputs used to train the U-Net**, for some or all of the training/test areas (or a smaller
   subset of days). At the moment we regenerate them with a newer SOLWEIG implementation, so our labels are close to
   yours but not identical.
2. **The DEM (or nDSM) for the 500 m areas.** We understand it is released by the city on request; if you are not
   able to share it, could you tell us whom at the Vermessungsamt Freiburg we should contact?
3. **The SOLWEIG settings** you used for the training data (version, land-cover parameters, which days and hours
   were simulated, and whether night hours were included).

We will use the data only for this coursework, will not redistribute it, and will cite your papers and the Zenodo
records. If the street-sensor data could also be shared for academic coursework, we would use it only to report the
models' error against observations, as in your Table 4.

Kind regards,
Soham, Pragya and Neeti
MSc Artificial Intelligence, Plaksha University
