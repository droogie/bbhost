#pragma once

// The face jobs' removal, waiting for the worker (#261, #284).
//
// The game shapes each character's head on a thread of its own (FaceGen: 50
// shape modes blended into the head's vertices, sub_1c56290). Its manager keeps
// the jobs in lists; the thread (sub_1c4ba80) holds the list's lock (+0x120)
// while it runs them, and a job names its inputs - the coefficients, the head's
// mesh, the vertices to write - by pointers into what the character owns.
//
// A character that goes takes its job off first (sub_1c4b740) and then frees
// all of that. With the thread in the middle of its jobs the removal did not
// wait: it tried the lock (0x1c4b921), and when it was held put the job on a
// list to be deleted later and returned as if it were off. The inputs were
// freed all the same, and the thread read them after: null, small numbers or
// other data in the coefficients' place (reads at 0x1c56450, once at
// 0x1c562dc), as a load into Cathedral Ward or a respawn there ended. The jobs
// yield their core as they go, so on a processor with four threads the loading
// around them stretched that window to one load in two (an i3-8100).
//
// The removal of the thread's other kind of job (sub_1c4b3d0: the head's
// texture), which the same callers call straight after this one, takes its lock
// and waits. So does this one now: the lock is tried as the game tries it, and
// when the thread has it, waited for. The job is off the list when the removal
// returns, and nothing runs that reads what is freed next.
//
// BBHOST_FACEGEN_WAIT=0: as the game has it.
// BBHOST_TEST_FACEGEN_SLOW=<ms> (a test): the thread sleeps that long, its lock
// held, before each job it runs - what a busy processor does to it.

struct ElfImage;

void facegen_jobs_install(ElfImage* image);
// The exit report's line: removals, those that found the thread in its jobs,
// and the time they waited.
void facegen_jobs_report();
