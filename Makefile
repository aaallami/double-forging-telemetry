PYTHON ?= python3
OUT    ?= results
DATA   ?= data
VAL     = $(OUT)/validation

.PHONY: all sim figures data validation clean

all: figures

sim: $(OUT)/hitandrun_results.json

$(OUT)/results.json:
	$(PYTHON) -m xlayer.sim $(OUT)

$(OUT)/exposure_results.json: $(OUT)/results.json
	$(PYTHON) -m xlayer.exposure $(OUT)

# hitandrun reads exposure_results.json
$(OUT)/hitandrun_results.json: $(OUT)/exposure_results.json
	$(PYTHON) -m xlayer.hitandrun $(OUT)

figures: sim
	$(PYTHON) plots/simulation.py $(OUT)
	$(PYTHON) plots/exposure.py $(OUT)
	$(PYTHON) plots/hitandrun.py $(OUT)

data:
	mkdir -p $(DATA)
	test -d $(DATA)/hai || git clone --depth 1 https://github.com/icsdataset/hai.git $(DATA)/hai
	test -d $(DATA)/csi || git clone --depth 1 https://github.com/qiang5love1314/CSI-dataset-for-indoor-localization.git $(DATA)/csi

# csi.py fuses its CSI scores with the HAI level residual, so hai runs first
validation: data
	mkdir -p $(VAL)
	$(PYTHON) -m validation.hai $(DATA)/hai/hai-21.03 $(VAL)
	$(PYTHON) -m validation.csi $(DATA)/csi $(VAL)/hai_scores_for_fusion.npz $(VAL)
	$(PYTHON) -m validation.sim_reference $(VAL)/sim_reference.json
	$(PYTHON) plots/validation.py $(VAL)

clean:
	rm -rf $(OUT)
