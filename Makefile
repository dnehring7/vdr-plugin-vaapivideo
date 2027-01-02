# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026-2027 Dirk Nehring <dnehring@gmx.net>
#
# VAAPI Video plugin for the Video Disk Recorder
#

# The name of this plugin, for VDR's '-P' option; the main source file carries it too.

PLUGIN = vaapivideo

# Every rule is spelled out below: without the built-in ones make does not probe each prerequisite
# for RCS/SCCS/compiler rules.
MAKEFLAGS += --no-builtin-rules

### The version number of this plugin (taken from src/common.h):

VERSION = $(shell sed -n 's/.*PLUGIN_VERSION[^"]*"\([^"]*\)".*/\1/p' src/common.h)

### The directory environment:

# Package data if installed, else that of the VDR source tree the build runs in:
PKG_CONFIG ?= pkg-config
PKGCFG = $(if $(VDRDIR),$(shell $(PKG_CONFIG) --variable=$(1) $(VDRDIR)/vdr.pc),$(shell PKG_CONFIG_PATH="$$PKG_CONFIG_PATH:../../.." $(PKG_CONFIG) --variable=$(1) vdr))
# A pkg-config call is a process chain (Fedora's wrapper runs rpm), and = reruns it on each use:
# what every run needs is expanded once (:=), what is read once or only by install stays =.
LIBDIR = $(call PKGCFG,libdir)
LOCDIR := $(call PKGCFG,locdir)
PLGCFG = $(call PKGCFG,plgcfg)

### The compiler options:

CXXFLAGS := $(call PKGCFG,cxxflags)

### The version number of VDR's plugin API:

APIVERSION = $(call PKGCFG,apiversion)

### Allow user defined options to overwrite defaults:

-include $(PLGCFG)

# ------------------------------------------------------------
# Dependencies (pkg-config)
# ------------------------------------------------------------
REQUIRED_LIBS = alsa libavcodec libavfilter libavformat libavutil libdrm libswresample libva-drm

# pkg-config fails and names a missing package; goals that never compile skip the verdict.
REQUIRED_CFLAGS := $(shell $(PKG_CONFIG) --cflags $(REQUIRED_LIBS))
ifneq ($(.SHELLSTATUS),0)
ifeq ($(filter clean dist docs check-docs-defaults indent i18n,$(MAKECMDGOALS)),)
$(error pkg-config: required libraries missing (needs $(REQUIRED_LIBS)))
endif
endif

# ------------------------------------------------------------
# Sanitizers -- `make SANITIZE=thread` (or =address); empty = packaging build.
# ------------------------------------------------------------
# TSan and ASan cannot coexist in one process. The flags REPLACE VDR's cxxflags, as core's -O3/-flto
# would defeat -Og/-fno-lto (the dropped VDR defines are no-ops on LP64, so no ABI skew).
SANITIZE ?=

ifeq ($(SANITIZE),thread)
CXXFLAGS := -g -Og -fno-omit-frame-pointer -fno-lto \
           -fsanitize=thread \
           -ftrivial-auto-var-init=zero
else ifeq ($(SANITIZE),address)
CXXFLAGS := -g -Og -fno-omit-frame-pointer -fno-lto \
           -fsanitize=address,undefined,leak \
           -fsanitize-address-use-after-scope \
           -fstack-protector-strong \
           -ftrivial-auto-var-init=zero
else ifneq ($(SANITIZE),)
$(error SANITIZE must be one of: thread, address, or empty)
endif

# TSan runtime setup:
#   TSAN_OPTIONS="log_path=/var/tmp/vdr-tsan:log_exe_name=1:strip_path_prefix=/srv/vdr-packages:history_size=7:second_deadlock_stack=1:print_full_thread_history=1:malloc_context_size=10:memory_limit_mb=16384:exitcode=0:suppressions=/etc/vdr/tsan-suppressions.txt:print_suppressions=1"
#   LD_PRELOAD="/usr/lib64/libtsan.so.2"  # only when the core is NOT TSan-built (stock vdr)
#
# - Set in /etc/sysconfig/vdr; reports land in /var/tmp/vdr-tsan.vdr.<pid>. log_path is mandatory
#   for a daemon (stderr goes to /dev/null), exitcode=0 keeps systemd from restart-looping on a
#   finding, and without the suppressions file libtsan aborts at startup.
# - Build VDR core with the same flags via Make.config in the core tree: on make's command line they
#   would silence the core Makefile's own `CXXFLAGS +=`. The vdr binary then links libtsan itself. A
#   stock vdr needs the LD_PRELOAD: pulled in first by dlopen, the runtime cannot allocate its
#   static TLS block.
#
# ASan run: LD_PRELOAD libasan/libubsan and e.g.
#   ASAN_OPTIONS="detect_leaks=1:abort_on_error=1:fast_unwind_on_malloc=0:detect_stack_use_after_return=1"
#   UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=0"

# Development warnings: `make DEV_WARNINGS=1`; the default is lenient, for packaging.
DEV_WARNINGS ?= 0
ifeq ($(DEV_WARNINGS),1)
CXXFLAGS += -pedantic-errors -Wall -Wextra
CXXFLAGS += -Wformat=2 -Wconversion -Wsign-conversion -Wshadow -Werror -Wnull-dereference
endif

# libstdc++ debug mode: bounds checks on iterators, vectors and strings. WARNING: changes the ABI,
# so VDR and all plugins need this flag too.
#CXXFLAGS += -D_GLIBCXX_DEBUG -D_GLIBCXX_DEBUG_PEDANTIC

# GCC static analyzer (slow): null dereference, use after free, double free.
#CXXFLAGS += -fanalyzer

CXXFLAGS += -std=c++20 -fPIC
CXXFLAGS += -DPLUGIN_NAME_I18N='"$(PLUGIN)"'
CXXFLAGS += -I$(VDRDIR)/include -I.
CXXFLAGS += $(REQUIRED_CFLAGS)

ifeq ($(origin RPM_ARCH),undefined)
LDFLAGS := $(filter-out %redhat-package-notes,$(LDFLAGS))
endif

# From the final CXXFLAGS, not from SANITIZE, so compile and link cannot disagree: a sanitizer-built
# core also injects -fsanitize through vdr.pc. Adds only the DT_NEEDED: the runtime must already be
# in the process (see the TSan setup above).
LDFLAGS += $(filter -fsanitize=%,$(CXXFLAGS))

SO_LDFLAGS = $(LDFLAGS) -shared -Wl,--no-as-needed

LDLIBS = $(shell $(PKG_CONFIG) --libs $(REQUIRED_LIBS)) -pthread

# ------------------------------------------------------------
# Sources / targets
# ------------------------------------------------------------
SOURCES = $(PLUGIN).cpp \
          src/audio.cpp \
          src/caps.cpp \
          src/config.cpp \
          src/decoder.cpp \
          src/device.cpp \
          src/display.cpp \
          src/filter.cpp \
          src/hyperion.cpp \
          src/image.cpp \
          src/kms.cpp \
          src/mediaplayer.cpp \
          src/osd.cpp \
          src/pes.cpp \
          src/pip.cpp \
          src/stream.cpp \
          src/subtitle.cpp

# Build Artifacts
OBJECTS = $(SOURCES:.cpp=.o)
SOFILE = libvdr-$(PLUGIN).so
HEADERS := $(wildcard src/*.h)

# Build Targets
.PHONY: all clean install install-dirs install-lib install-i18n i18n dist indent lint docs check-docs-defaults probe FORCE

all: $(SOFILE) i18n

$(SOFILE): $(OBJECTS)
	$(CXX) $(SO_LDFLAGS) $(OBJECTS) -o $@ $(LDLIBS)

# Compiler and flags of the last build, rewritten only when they change. A flag on the command line
# (SANITIZE=, DEV_WARNINGS=) touches no file, so stale objects would survive the switch, and TSan
# misses races and reports bogus ones when it sees only part of the plugin. CXXFLAGS comes from
# vdr.pc, not the environment, so a packaging `make install` sees the build's.
BUILD_FLAGS = .build-flags
$(BUILD_FLAGS): FORCE
	@flags='$(subst ','\'',$(CXX) $(CXXFLAGS))'; \
	if [ "$$flags" != "$$(cat $@ 2>/dev/null)" ]; then printf '%s\n' "$$flags" > $@; fi

FORCE:

# Makefile is a prerequisite, as a flag edited here must invalidate every object.
%.o: %.cpp $(HEADERS) Makefile $(BUILD_FLAGS)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# ------------------------------------------------------------
# Internationalization (VDR newplugin template)
# ------------------------------------------------------------
# The .pot covers the headers too: config.h and common.h carry trNOOP() labels. Building refreshes
# po/*.po against it (msgmerge), as in every VDR plugin.
PODIR    = po
I18Npo   := $(wildcard $(PODIR)/*.po)
I18Nmo   = $(I18Npo:.po=.mo)
I18Nmsgs = $(addprefix $(DESTDIR)$(LOCDIR)/,$(addsuffix /LC_MESSAGES/vdr-$(PLUGIN).mo,$(notdir $(basename $(I18Npo)))))
I18Npot  = $(PODIR)/$(PLUGIN).pot

%.mo: %.po
	msgfmt -c -o $@ $<

# The catalogs follow the setup page: its items, then their values, then the rest by file ($^ drops repeats).
$(I18Npot): vaapivideo.cpp src/config.h $(sort $(SOURCES) $(HEADERS))
	xgettext -C -cTRANSLATORS --no-wrap --no-location -k -ktr -ktrNOOP --from-code=UTF-8 \
		--package-name=vdr-$(PLUGIN) --package-version=$(VERSION) \
		--msgid-bugs-address='https://github.com/dnehring7/vdr-plugin-$(PLUGIN)/issues' -o $@ $^

%.po: $(I18Npot)
	msgmerge -U --no-wrap --no-location --backup=none -q -N $@ $<
	@touch $@

$(I18Nmsgs): $(DESTDIR)$(LOCDIR)/%/LC_MESSAGES/vdr-$(PLUGIN).mo: $(PODIR)/%.mo | install-dirs
	install -D -m644 $< $@

i18n: $(I18Nmo) $(I18Npot)

install-i18n: $(I18Nmsgs)

# Standalone VAAPI capability prober
PROBE_BIN = vaapivideo-probe
PROBE_SRC = vaapivideo-probe.cpp
PROBE_PKGS = libdrm libva-drm

probe: $(PROBE_BIN)

$(PROBE_BIN): $(PROBE_SRC) Makefile $(BUILD_FLAGS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(shell $(PKG_CONFIG) --cflags $(PROBE_PKGS)) \
		$< $(shell $(PKG_CONFIG) --libs $(PROBE_PKGS)) -o $@

# Format source code using clang-format
indent:
	@echo "Formatting source code..."
	@if command -v clang-format >/dev/null 2>&1; then \
        clang-format -i $(SOURCES) $(HEADERS) $(PROBE_SRC); \
        echo "Code formatted with clang-format"; \
    else \
        echo "clang-format not found, skipping formatting"; \
    fi

clean:
	@-rm -f $(OBJECTS) $(SOFILE) $(PROBE_BIN) $(BUILD_FLAGS)
	@-rm -f *.so *.tgz core* *~ src/*~
	@-rm -rf docs .lint
	@-rm -f $(PODIR)/*.mo $(PODIR)/*.pot

install: install-lib install-i18n

# One call creates the parents the installs share: concurrent "install -D" calls race on them with
# uutils (Ubuntu's default install), failing make -j install at random.
install-dirs:
	install -d $(DESTDIR)$(LIBDIR) $(DESTDIR)$(LOCDIR)

install-lib: $(SOFILE) | install-dirs
	install -D $< $(DESTDIR)$(LIBDIR)/$<.$(APIVERSION)

dist: clean
	@-rm -f ../vdr-$(PLUGIN)-$(VERSION).tar.gz
	@cd .. && tar czf vdr-$(PLUGIN)-$(VERSION).tar.gz \
		--transform='s/^vdr-plugin-$(PLUGIN)/vdr-plugin-$(PLUGIN)-$(VERSION)/' \
		--exclude={.git,'*.tar.gz','*.o','*.so'} \
		vdr-plugin-$(PLUGIN)
	@echo "Distribution package created as ../vdr-$(PLUGIN)-$(VERSION).tar.gz"

# Doxygen silently drops the default value of a member whose brace-init clang-format wrapped
# (declaration + trailing ///< over ColumnLimit). The pattern is "IDENT{" at the line end, then a
# lone "value};": aggregates keep their comma or open "{{". Fix: move the comment above the member
# as "///".
check-docs-defaults:
	@awk '/[[:alnum:]_]\{[[:space:]]*$$/ { decl = $$0; file = FILENAME; line = FNR; next } \
	      decl != "" { if ($$0 ~ /^[[:space:]]*[^,{}]+\};/) { \
	          printf "%s:%d: wrapped default value -- Doxygen drops it:\n  %s\n  %s\n", \
	                 file, line, decl, $$0; rc = 1 } decl = "" } \
	      END { exit rc }' $(SOURCES) $(HEADERS) $(PROBE_SRC) \
	  || { echo "make docs: put the initializer on one line (see comment in Makefile)"; exit 1; }

docs: check-docs-defaults
	@command -v doxygen >/dev/null 2>&1 || { echo "doxygen not found"; exit 1; }
	@doxygen && echo "Doxygen documentation written to docs/html/index.html"

# Static analysis with clang-tidy (checks in .clang-tidy), without the GCC flags clang does not
# know.
CLANG_CXXFLAGS = $(filter-out -Wno-complain-wrong-lang -specs=% -grecord-gcc-switches -fanalyzer,$(CXXFLAGS))
PROBE_CLANG_CXXFLAGS = $(filter-out -I/usr/include/ffmpeg,$(CLANG_CXXFLAGS)) \
	$(shell $(PKG_CONFIG) --cflags $(PROBE_PKGS))

# Parallel lint jobs; override with `make lint NJOBS=N`.
NJOBS ?= $(shell nproc 2>/dev/null || echo 1)

# A stamp per source re-lints only what changed, and -j spreads the single-threaded clang-tidy over
# the cores.
LINT_STAMPS = $(SOURCES:%.cpp=.lint/%.stamp) $(PROBE_SRC:%.cpp=.lint/%.stamp)

lint:
	@if ! command -v clang-tidy >/dev/null 2>&1; then \
		echo "clang-tidy not found"; \
		exit 0; \
	fi; \
	echo "Running clang-tidy analysis (NJOBS=$(NJOBS))..."; \
	$(MAKE) --no-print-directory -j$(NJOBS) $(LINT_STAMPS)

# The probe has a rule of its own, which make prefers to the pattern rule, for its libdrm/libva
# flags. .clang-tidy and Makefile are prerequisites, so changed checks or flags re-lint.
.lint/$(PROBE_SRC:%.cpp=%.stamp): $(PROBE_SRC) .clang-tidy Makefile
	@mkdir -p $(dir $@)
	@clang-tidy $< --quiet -- $(PROBE_CLANG_CXXFLAGS)
	@touch $@

# Any header change re-lints, as a symbol included through it may have moved or changed.
.lint/%.stamp: %.cpp $(HEADERS) .clang-tidy Makefile
	@mkdir -p $(dir $@)
	@clang-tidy $< --quiet -- $(CLANG_CXXFLAGS)
	@touch $@
