# Package com.qn.beatfade.model: the Core ML model BeatFade analyses songs with, installed to
# /Library/Application Support/BeatFade (under the jailbreak root). No code is compiled: the build compiles
# src/BeatThisFinal0.mlpackage into layout/.../BeatThisFinal0.mlmodelc (xcrun coremlcompiler), only when it changed.
# To make the .mlpackage again from the checkpoint: python3 tools/convert.py final0 src/BeatThisFinal0.mlpackage
# Raise the version file's number when the model changes: songs analysed with another model are analysed again.
TARGET = iphone:clang:16.5:16.0

MODEL_SRC = src/BeatThisFinal0.mlpackage
MODEL_DIR = layout/Library/Application Support/BeatFade
MODEL_OUT = $(MODEL_DIR)/BeatThisFinal0.mlmodelc

include $(THEOS)/makefiles/common.mk
include $(THEOS_MAKE_PATH)/aggregate.mk

before-stage::
	@if [ ! -d "$(MODEL_OUT)" ] || [ -n "$$(find "$(MODEL_SRC)" -newer "$(MODEL_OUT)" -print -quit)" ]; then \
		echo "> Compiling $(MODEL_SRC)…"; \
		rm -rf "$(MODEL_OUT)" && \
		xcrun coremlcompiler compile "$(MODEL_SRC)" "$(MODEL_DIR)" >/dev/null && \
		touch "$(MODEL_OUT)"; \
	fi

clean::
	@rm -rf "$(MODEL_OUT)"
