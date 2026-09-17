"""Shared code: the TCN U-Net, the DDPM, data loading, metrics and plotting.

The scientific settings live in ``configs/paper.yaml``; this package only
implements them. Nothing here reads a path directly -- the stage scripts
resolve paths from the configuration and pass them in.
"""
