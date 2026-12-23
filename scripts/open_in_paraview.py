"""
ParaView loader for the DualSPHysics fishtank results (OpenFOAM coordinates).

    paraview --script=scripts\\open_in_paraview.py
or, in ParaView: View > Python Shell > Run Script.

Loads water_surface.pvd (colored by Speed, 0-2 m/s like the OpenFOAM renders), tank.pvd (translucent
glass) and fluid.pvd (SPH particles, hidden by default), with the same 3/4 camera as render_simulation.py.
Set CASE_DIR below (or the FISHTANK_CASE environment variable) if the case lives elsewhere.
"""
import os

from paraview.simple import (ColorBy, GetActiveViewOrCreate, GetAnimationScene, GetColorTransferFunction,
                             PVDReader, Render, Show, Hide)

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
CASE_DIR = os.environ.get("FISHTANK_CASE", os.path.join(HERE, "..", "cases", "fishtank_pour"))
PV_DIR = os.path.normpath(os.path.join(CASE_DIR, "out", "paraview"))

view = GetActiveViewOrCreate("RenderView")
surface = PVDReader(registrationName="water_surface", FileName=os.path.join(PV_DIR, "water_surface.pvd"))
tank = PVDReader(registrationName="tank", FileName=os.path.join(PV_DIR, "tank.pvd"))
fluid = PVDReader(registrationName="fluid", FileName=os.path.join(PV_DIR, "fluid.pvd"))

sd = Show(surface, view)
ColorBy(sd, ("POINTS", "Speed"))
lut = GetColorTransferFunction("Speed")
lut.ApplyPreset("Blue - Green - Orange", True)
lut.RescaleTransferFunction(0.0, 2.0)
sd.SetScalarBarVisibility(view, True)

td = Show(tank, view)
td.DiffuseColor = [0.89, 0.91, 0.94]
td.Opacity = 0.2

fd = Show(fluid, view)
ColorBy(fd, ("POINTS", "Speed"))
fd.SetRepresentationType("Points")
fd.PointSize = 2
Hide(fluid, view)

view.CameraPosition = [0.36, 0.28, 1.52]
view.CameraFocalPoint = [0.20, 0.14, 0.08]
view.CameraViewUp = [0.0, 1.0, 0.0]
scene = GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()
Render()
