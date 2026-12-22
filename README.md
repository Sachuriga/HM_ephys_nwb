# HM_ephys_nwb

Spike sorting and plotting scripts for rat HexMaze recordings: sorting Trodes data,
and plotting NWB unit data together with behavioural tracking.

## Requirements

Python with `numpy`, `pandas`, `scipy`, `matplotlib`, `networkx`, `pynwb`, `openpyxl`,
`spikeinterface`, `probeinterface` and MountainSort4.

## Scripts

Run these from the `src` folder, except where noted.

### Spike sorting

```bash
python sorting.py --input_folder /path/to/data
```

Finds every `*_group0.dat` file inside `.raw` folders. Each file is band-pass filtered
(300-6000 Hz), median referenced, whitened and sorted per tetrode with MountainSort4.
The probe is set up as 32 tetrodes. Results are written to `<name>_sorting_output` next
to the `.raw` folder, including a Phy export. Earlier results in that folder are replaced.

### Trial plots

```bash
python plot_trials.py -o /path/to/session
```

Reads the `.log` files in the session folder, plus an optional node-sequence `.txt` file
and an optional `*RecordingMeta.xlsx` file. Saves `<log name>_analysis_final.pdf` there.

### Rate maps per trial

```bash
python generate_rate_maps.py -o /path/to/logs -n sorting.nwb -out neuron_trial_pdfs
```

Saves the rate maps of each unit as PDF. To draw the maze nodes on top, run it from the
repository root as `python src/generate_rate_maps.py ...`, because it looks for
`src/tools/node_list_new.csv`.

### Unit overviews

```bash
python generate_unit_overviews.py -n sorting.nwb -c coordinates.csv -s seconds.csv -out summary.pdf
```

Creates a four-panel overview of each unit whose `quality` is `good`. The coordinates CSV
needs `Rat_X` and `Rat_Y`; the seconds CSV needs `Seconds From Creation`.

`runner.sh` shows how the plotting scripts are called. Edit its paths before using it.
