from typing import Optional, Dict, Any

from PyGEECSPlotter.displayers.lineouts.lineout_waterfall import LineoutWaterfall
import PyGEECSPlotter.utils.geecs_cmaps as gcm

_CHANNELS = {
    't': ('TurboICT', 'TurboICT [V]'),
    'tfar': ('ICTFar', 'ICT Far [mV]'),
}


class TurboICTWaterfall(LineoutWaterfall):
    """
    Every shot's ICT scope trace stacked into one image: one row per shot,
    x = time [ns], colour = signal.

    A ``LineoutWaterfall`` on the pairs ``TurboICTAnalyzer`` puts in
    ``aux``: ``channel='t'`` for the TurboICT [V], ``'tfar'`` for the
    ICT Far [mV].

    Parameters
    ----------
    analyzer : TurboICTAnalyzer
    channel : {'t', 'tfar'}
    y_column, overlay_y_values, display_dict, output_subdir, timestamp_files :
        As for ``LineoutWaterfall`` (``display_dict`` keys ``cmap``,
        ``vmin``, ``vmax``, ``xlim``, ...).
    """

    def __init__(
        self,
        analyzer,
        channel: str = 't',
        y_column=None,
        overlay_y_values: bool = False,
        display_dict: Optional[Dict[str, Any]] = None,
        output_subdir: Optional[str] = None,
        timestamp_files: bool = True,
    ):
        if channel not in _CHANNELS:
            raise ValueError(f"channel must be one of {list(_CHANNELS)}, got {channel!r}")
        label, unit = _CHANNELS[channel]
        dd = {'cmap': gcm.white_blue_yellow(), 'xlabel': 'Time [ns]', 'cbar_label': unit}
        dd.update(display_dict or {})
        super().__init__(analyzer, axis=channel, y_column=y_column,
                         overlay_y_values=overlay_y_values, display_dict=dd,
                         output_subdir=output_subdir, timestamp_files=timestamp_files)
        self.channel_label = label
        diag = analyzer.output_diagnostic or analyzer.diagnostic
        self.name = f'{diag}_{label}_waterfall'

    def display(self, scan, fig=None, ax=None):
        fig, ax = super().display(scan, fig=fig, ax=ax)
        ax.set_title(scan.scan_data_title(f'{self.channel_label} trace waterfall'))
        return fig, ax
