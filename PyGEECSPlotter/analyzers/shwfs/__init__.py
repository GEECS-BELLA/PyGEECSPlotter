"""Home-made Shack-Hartmann wavefront sensor analyzers.

Thin framework wrappers around the private ``pw_py_shwfs`` package
(calibration, spot centroids, slopes and mode fits all live there), which
must be installed to import these modules:

    shwfs_analysis   SHWFSAnalyzer (one camera -> tilt, 1/R, astigmatism per shot)
                     SHWFSPairAnalyzer (two cameras on the same shots)
                     paired_summary (scan-level common / independent change noise)

Nothing is imported here, so this package stays importable without it.
"""
