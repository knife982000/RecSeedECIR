CC      = gcc
CFLAGS  = -std=gnu11 -O2 -Wall -Wextra -D_GNU_SOURCE -Iinclude
LDFLAGS = -lm -lpthread

COMMON_SRCS = src/specialfunc.c src/stats.c src/csvio.c src/groupdata.c src/threadpool.c src/util.c src/analysis_core.c
COMMON_OBJS = $(COMMON_SRCS:.c=.o)

BUILD = build

.PHONY: all clean

all: $(BUILD)/analyze $(BUILD)/analyze_per_group

$(BUILD)/analyze: src/analyze.c $(COMMON_OBJS)
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -o $@ src/analyze.c $(COMMON_OBJS) $(LDFLAGS)

$(BUILD)/analyze_per_group: src/analyze_per_group.c $(COMMON_OBJS) src/jsonmin.o
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -o $@ src/analyze_per_group.c src/jsonmin.o $(COMMON_OBJS) $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -f $(COMMON_OBJS) src/jsonmin.o
	rm -rf $(BUILD)
