CC      ?= gcc
OPT     ?= -O3 -march=native -mprefer-vector-width=512
CFLAGS  ?= $(OPT) -fopenmp -fno-math-errno -ffp-contract=fast -Wall -Wextra -Wno-unused-parameter
LIBS    ?= -lopenblas -lm
KERNEL  := ../src/qernel/_native/qk.c
DEFS    := -DQK_QUERY_PAR=1
B       := build

all: $(B)/libqernel.a $(B)/libqernel.so $(B)/test_qernel $(B)/qbench $(B)/qernel-runtime $(B)/libqernel_rt.so $(B)/test_runtime $(B)/test_qmps

$(B):
	mkdir -p $(B)

$(B)/flags: FORCE | $(B)
	@echo '$(CC) $(CFLAGS) $(DEFS) $(LIBS)' | cmp -s - $@ || echo '$(CC) $(CFLAGS) $(DEFS) $(LIBS)' > $@

.PHONY: FORCE
FORCE:

$(B)/qk.o: $(KERNEL) $(B)/flags | $(B)
	$(CC) $(CFLAGS) $(DEFS) -std=c99 -fPIC -c $< -o $@

$(B)/qernel.o: src/qernel.c src/qk.h include/qernel.h $(B)/flags | $(B)
	$(CC) $(CFLAGS) -std=gnu11 -fPIC -c $< -o $@

$(B)/libqernel.a: $(B)/qk.o $(B)/qernel.o
	ar rcs $@ $^

$(B)/libqernel.so: $(B)/qk.o $(B)/qernel.o
	$(CC) $(CFLAGS) -shared $^ -o $@ $(LIBS)

$(B)/test_qernel: tests/test_qernel.c tests/check_vectors.h src/qernel.c $(B)/qk.o include/qernel.h src/qk.h
	$(CC) $(CFLAGS) -std=gnu11 $< $(B)/qk.o -o $@ $(LIBS)

asan: tests/test_qernel.c tests/check_vectors.h src/qernel.c $(KERNEL) | $(B)
	$(CC) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -march=native -mno-avx512f -fopenmp -fno-math-errno -ffp-contract=fast \
	    $(DEFS) -std=gnu11 -Isrc tests/test_qernel.c $(KERNEL) -o $(B)/test_qernel_asan $(LIBS)
	./$(B)/test_qernel_asan

$(B)/qrt_client.o: src/qrt_client.c include/qernel_rt.h $(B)/flags | $(B)
	$(CC) $(CFLAGS) -std=gnu11 -fPIC -c $< -o $@

$(B)/libqernel_rt.so: $(B)/qrt_client.o
	$(CC) -shared $< -o $@

$(B)/qernel-runtime: src/qrt_server.c $(B)/qrt_client.o $(B)/libqernel.a include/qernel.h include/qernel_rt.h
	$(CC) $(CFLAGS) -std=gnu11 -pthread src/qrt_server.c $(B)/qrt_client.o $(B)/libqernel.a -o $@ $(LIBS)

$(B)/test_runtime: tests/test_runtime.c $(B)/qrt_client.o $(B)/libqernel.a include/qernel_rt.h include/qernel.h
	$(CC) $(CFLAGS) -std=gnu11 -pthread $< $(B)/qrt_client.o $(B)/libqernel.a -o $@ $(LIBS)

QMPS := ../src/qernel/_native/qmps.c
$(B)/test_qmps: tests/test_qmps.c $(QMPS) $(B)/flags | $(B)
	$(CC) $(CFLAGS) -std=gnu11 $< -o $@ $(LIBS)

asan_qmps: tests/test_qmps.c $(QMPS) | $(B)
	$(CC) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -march=native -mno-avx512f -fopenmp -fno-math-errno -ffp-contract=fast \
	    -std=gnu11 tests/test_qmps.c -o $(B)/test_qmps_asan $(LIBS)
	./$(B)/test_qmps_asan

$(B)/qbench: tools/qbench.c $(B)/libqernel.a include/qernel.h
	$(CC) $(CFLAGS) -std=gnu11 $< $(B)/libqernel.a -o $@ $(LIBS)

test: $(B)/test_qernel $(B)/test_runtime $(B)/qernel-runtime $(B)/test_qmps
	@./$(B)/test_qernel > $(B)/run1.log; r1=$$?; cat $(B)/run1.log; \
	OMP_THREAD_LIMIT=2 ./$(B)/test_qernel > $(B)/run2.log; r2=$$?; echo "again with OMP_THREAD_LIMIT=2:"; tail -1 $(B)/run2.log; \
	OMP_WAIT_POLICY=PASSIVE ./$(B)/test_qernel > $(B)/run3.log; r3=$$?; echo "again with OMP_WAIT_POLICY=PASSIVE:"; tail -1 $(B)/run3.log; \
	grep PARDIGEST $(B)/run1.log > $(B)/digest1; grep PARDIGEST $(B)/run2.log > $(B)/digest2; \
	if cmp -s $(B)/digest1 $(B)/digest2; then echo "threaded kernels: the same bits with 2 threads as with 4 ($$(cat $(B)/digest1))"; \
	else echo "FAIL: threaded kernels give different bits with 2 threads"; r1=1; fi; \
	echo "the runtime (a server process and its C client):"; ./$(B)/test_runtime ./$(B)/qernel-runtime; r4=$$?; \
	echo "the matrix-product-state engine:"; ./$(B)/test_qmps; r5=$$?; \
	exit $$((r1 + r2 + r3 + r4 + r5))

PKG := ../src/qernel/_native/core
sync:
	mkdir -p $(PKG)/src $(PKG)/include
	cp src/qernel.c src/qk.h src/qrt_server.c src/qrt_client.c $(PKG)/src/
	cp include/qernel.h include/qernel_rt.h $(PKG)/include/

clean:
	rm -rf $(B)

.PHONY: all test asan asan_qmps sync clean
