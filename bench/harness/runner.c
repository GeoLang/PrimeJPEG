/* runner CPUS LIMIT CMD [ARG...] : runs CMD (an absolute path) pinned to CPUS (as 0,2,4), stops it
   after LIMIT seconds, and prints "ok MS KIB", "exitN", "sigN" or "hang". Time runs from just
   before the start to the exit; KIB is the peak memory of CMD. Linux counts the memory peak of the
   process that started a program as part of the program's own peak, so programs are started from
   this small process rather than from Python, whose memory would floor every reading. CMD's output
   goes to /dev/null; its arguments and environment are passed on unchanged. */
#define _GNU_SOURCE
#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static pid_t child;
static volatile sig_atomic_t hung;

static void on_alarm(int s)
{
    (void)s;
    hung = 1;
    kill(child, SIGKILL);
}

int main(int argc, char** argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: runner CPUS LIMIT CMD [ARG...]\n");
        return 64;
    }
    cpu_set_t set;
    CPU_ZERO(&set);
    for (char* p = argv[1]; *p;) {
        CPU_SET((int)strtol(p, &p, 10), &set);
        if (*p == ',') p++;
    }
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    child = fork();
    if (child == 0) {
        int n = open("/dev/null", O_WRONLY);
        dup2(n, 1);
        dup2(n, 2);
        sched_setaffinity(0, sizeof set, &set);
        execv(argv[3], argv + 3);
        _exit(127);
    }
    signal(SIGALRM, on_alarm);
    alarm((unsigned)atoi(argv[2]));
    int st;
    struct rusage ru;
    while (wait4(child, &st, 0, &ru) < 0) {}
    clock_gettime(CLOCK_MONOTONIC, &b);
    if (hung)
        puts("hang");
    else if (WIFSIGNALED(st))
        printf("sig%d\n", WTERMSIG(st));
    else if (WEXITSTATUS(st))
        printf("exit%d\n", WEXITSTATUS(st));
    else
        printf("ok %.3f %ld\n", (double)(b.tv_sec - a.tv_sec) * 1e3 + (double)(b.tv_nsec - a.tv_nsec) / 1e6,
               ru.ru_maxrss);
    return 0;
}
