CC      = gcc
CFLAGS  = -std=gnu11 -O2 -Wall -Wextra -D_GNU_SOURCE -Iinclude
LDFLAGS = -lm -lpthread

COMMON_SRCS = src/specialfunc.c src/util.c src/threadpool.c src/sim_core.c src/recsio.c
COMMON_OBJS = $(COMMON_SRCS:.c=.o)

BUILD = build

.PHONY: all clean

all: $(BUILD)/sim_analysis

$(BUILD)/sim_analysis: src/sim_analysis.c $(COMMON_OBJS)
	mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -o $@ src/sim_analysis.c $(COMMON_OBJS) $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c -o $@ $<

clean:
	rm -f $(COMMON_OBJS)
	rm -rf $(BUILD)
