# StepForge

Import and export STEP (.step/.stp) files in Blender, in pure Python and NumPy.
No OpenCASCADE, no extra wheels: NumPy ships with Blender, so the add-on runs
the same on Windows, macOS (Intel and Apple Silicon) and Linux, including ARM.

## Install

- From Blender: *Edit → Preferences → Get Extensions*, search for **StepForge**
  ([extensions.blender.org](https://extensions.blender.org/add-ons/step-forge/)).
- Or download `step_forge-<version>.zip` from
  [Releases](https://github.com/RandomLambda/StepForge/releases) and use
  *Install from Disk*.

Requires Blender 4.2 or later.

## Import

- **Real B-rep surfaces:** planes, cylinders, cones, spheres, tori and NURBS,
  with trimmed faces and holes. AP242 tessellated STEP imports too.
- **One Detail setting** scales the tessellation to the part's size. Manual
  Settings give presets, chord tolerance, units, weld distance and shading.
- **Organized result:** one object per solid, named from the file's
  `PRODUCT` entries; assemblies with more than one part get a collection
  named after the file.
- **Drag and drop** a `.step`/`.stp` file into the viewport, or use
  *File → Import*.

## Export

- **Tessellated** (default): writes the mesh as an AP242 tessellated solid.
  It re-imports to the same mesh, any number of round trips.
- **Curved** (experimental): fits planes, cylinders, cones, spheres and
  B-spline surfaces to the mesh, so a radius arrives as a real curve in CAD.
  Best for a one-off hand-off.

## Performance

Import and export run in a background process at low priority, so Blender
stays responsive; Esc cancels. Large files use several CPU cores (by default
all but one; set *Worker Processes* in the add-on preferences).

## Issues

Report problems on the [issues page](https://github.com/RandomLambda/StepForge/issues).
A small STEP file that shows the problem helps most.

## License

GNU General Public License v3.0 or later, see [LICENSE](LICENSE).
