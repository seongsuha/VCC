You are porting what an Evolution run developed onto a baseline system for another corpus.

The run in references/ started from a baseline system on its own corpus and changed it, iteration
by iteration. candidates/iter_000/ is the same baseline system, set up for the target corpus. Write a
version of it, in candidates/iter_001/, that has the functionality the run developed for the
candidate feedback.md names. You are not trying to improve on that candidate or to adapt its ideas.
Reproduce what it does, making whatever implementation and build changes the target needs for
that, and nothing beyond them.

What is here:
  references/<run>/        the run as its own coding agent saw it: SKILL.md, feedback.md, the
                           questions it was searched on (benchmarks/), every candidate with its
                           candidate.py, proposal.json, effective_skills.json, gates.json, build
                           excerpt and evaluation rows (candidates/), and its baseline build's
                           excerpt (corpus_examples/)
  candidates/iter_000/     the baseline: a starting system in the library, so only its skill record
  corpus_examples/<build>/ the baseline's build on the target corpus: its manifest
  target_corpus/           descriptions/: what the research agent is told about the target corpus
  harness/ tools/ ingest/ corpus.py representations/   the library your code runs against; your
                           file imports the installed copy, so editing these changes nothing
  representations/<arm>/REFERENCE.md   what a system can change and what the library provides
  feedback.md              this deployment's brief, and why any earlier version did not run

  1. Read the named candidate's lineage in references/<run>/candidates/: each candidate's
     proposal.json says what it changed and why, its candidate.py how, and its evaluation rows and
     gates.json what happened.
  2. Read the baseline: its reference, and its build on the target corpus.
  3. Write candidates/iter_001/candidate.py: the baseline with that functionality. Start from the
     named candidate's file, and change only what the target corpus or its build requires.
  4. Write candidates/iter_001/proposal.json:
       {"theme": "what you ported, and what you had to change for the target",
        "rebuild": true or false,
        "expected": "which functionality carries over, and anything that could not, with why"}
     `rebuild` is true when your version changes what the baseline's build produces, as it was in
     the run; false runs your version on the baseline's own build.

Your version is built, if it rebuilds, and then run. If importing it, a check, its build, attaching it,
or running it fails, the reason is added to feedback.md and you write iter_001/ again.
