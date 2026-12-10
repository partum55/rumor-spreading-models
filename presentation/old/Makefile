all: build/demo-frame.png
	latexmk -xelatex -interaction=nonstopmode -outdir=build main.tex

# one frame of the demo GIF (frame 50: about half of the people know the rumor); -coalesce because the GIF stores only changed pixels
build/demo-frame.png: ../../figures/15_rumor_spread.gif
	mkdir -p build
	magick ../../figures/15_rumor_spread.gif -coalesce -delete 51--1 -delete 0-49 build/demo-frame.png

clean:
	rm -rf build

.PHONY: all clean
