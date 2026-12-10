---
layout: page
title: Tools
description: Tools of Derek Kuno-Williams.
---

<p class="lede">Software and utilities I have built.</p>

## Data plotting and visualization tools

<p class="note">Each tool runs in your browser and your files never leave your computer. Select a tool to open it, then choose files or drag them onto the tool.</p>

<div class="tools-wide">

{% include figsettings.html %}

<details class="disclosure tool" id="tool-cv">
  <summary><span class="role">Cyclic voltammetry plotter</span><span class="org">Plot CH Instruments and EC-Lab voltammograms, with baseline-corrected peak currents, semiderivative fitting and peak current against the square root of scan rate.</span></summary>
  {% include cvplotter.html %}
</details>

<details class="disclosure tool" id="tool-uvvis">
  <summary><span class="role">UV-Vis spectra and kinetics</span><span class="org">Plot Cary UV-Vis spectra as absorbance or molar absorptivity, or analyze a kinetics run with zero-, first- and second-order fits.</span></summary>
  {% include uvvis.html %}
</details>

<details class="disclosure tool" id="tool-fluor">
  <summary><span class="role">Fluorescence spectra and Stern–Volmer</span><span class="org">Plot emission, excitation and absorption spectra from the fluorimeter's .dat files or text files, normalized within a chosen range on one, split or stacked y axes, and build Stern–Volmer plots from emission integrated over a window, with several series fitted at once.</span></summary>
  {% include fluor.html %}
</details>

<details class="disclosure tool" id="tool-ir">
  <summary><span class="role">IR spectra plotter</span><span class="org">Plot Bruker OPUS, .txt and .dpt infrared spectra, converting between absorbance and transmittance, with wavenumber limits and a choice of which spectra to show.</span></summary>
  {% include irspec.html %}
</details>

<details class="disclosure tool" id="tool-mossbauer">
  <summary><span class="role">Mössbauer spectra fitting</span><span class="org">Fit ⁵⁷Fe Mössbauer spectra as sums of Lorentzian or Voigt quadrupole doublets, with automatic starting values, a choice of eight optimizers and an animated fit.</span></summary>
  {% include mossfit.html %}
</details>

<details class="disclosure tool" id="tool-epr">
  <summary><span class="role">CW EPR simulation and fitting</span><span class="org">Simulate and fit continuous-wave EPR spectra with TorchSpin, the PyTorch port of EasySpin, run in the browser: Bruker or text files, polynomial baseline correction, several components with g, line widths, g, H and A strain, zero-field splitting, hyperfine couplings and motion in solution, an automatic fit that searches for the spin system (radicals, nitroxides, metal centres, high-spin iron, two components), TorchSpin's interactive fitting panel with sliders, nuclei predicted from a formula or crystal structure, and TorchSpin and EasySpin scripts to take away.</span></summary>
  {% include eprfit.html %}
</details>

<details class="disclosure tool" id="tool-dft">
  <summary><span class="role">DFT input builder and output viewer</span><span class="org">Build molecules in 3D (draw atoms and bonds, attach groups and ligands, add hydrogens, clean up, SMILES) or open .xyz, .cif and .res files, write Gaussian and ORCA input files, and view Gaussian and ORCA results: optimization steps, animated vibrations, IR, Raman, UV-Vis and ECD spectra, TD-DFT excited states, molecular orbitals and spin densities from .fchk, Molden or ORCA output files (glossy, matte, mesh or translucent surfaces), charges and thermochemistry, mass spectra (isotope patterns, fragment ions) and collision diameters, a force-field optimizer, with CYLview-style figures saved as PNG, GLB 3D models or GIF animations.</span></summary>
  {% include dftview.html %}
</details>

<details class="disclosure tool" id="tool-structure">
  <summary><span class="role">Crystal structure and orbital viewer</span><span class="org">View .cif and .xyz structures in 3D as ball-and-stick, space-filling or ORTEP thermal ellipsoids, measure bond lengths, angles and torsions, add orbitals and densities from ORCA cube files, and save PNG, TIFF, SVG or GLB.</span></summary>
  {% include molview.html %}
</details>

</div>

<!-- toolloader.js loads each tool's libraries (Plotly, three.js, Pyodide) only when its section is opened -->
<script src="{{ '/public/js/figexport.js' | relative_url }}?v={{ site.time | date: '%s' }}"></script>
<script src="{{ '/public/js/toolloader.js' | relative_url }}?v={{ site.time | date: '%s' }}"></script>
<script src="{{ '/public/js/toolreset.js' | relative_url }}?v={{ site.time | date: '%s' }}"></script>
<script src="{{ '/public/js/samples.js' | relative_url }}?v={{ site.time | date: '%s' }}"></script>
<script src="{{ '/public/js/dropfiles.js' | relative_url }}?v={{ site.time | date: '%s' }}"></script>
<script src="{{ '/public/js/usage.js' | relative_url }}?v={{ site.time | date: '%s' }}"></script>
<script>
  // wide layout for this page (see cv.css)
  var wrapEl = document.querySelector(".wrap");
  if (wrapEl) wrapEl.classList.add("wide-page");
</script>
<script>
  // A plot drawn while its section was closed has no width; resize the plots when a section is opened.
  document.querySelectorAll("details.tool").forEach(function (d) {
    d.addEventListener("toggle", function () {
      if (!d.open || !window.Plotly) return;
      d.querySelectorAll(".js-plotly-plot").forEach(function (p) { try { Plotly.Plots.resize(p); } catch (e) {} });
    });
  });
  // a link such as tools.html#tool-uvvis opens that tool
  if (location.hash && /^#tool-/.test(location.hash)) {
    var target = document.querySelector(location.hash);
    if (target && target.tagName === "DETAILS") target.open = true;
  }
</script>
