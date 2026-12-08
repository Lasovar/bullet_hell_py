---
name: course-deliverables
description: Use at the end of each milestone, or when asked about the course requirements, UML diagram, or project report for bullet_hell_py.
---

# Course deliverables check

This is a Python course final project. These must be present and visible:

1. **OOP and encapsulation:** classes with clear responsibilities; pools encapsulate their arrays behind methods.
2. **Inheritance:** `Renderer`, `PostEffect`, `Scene`, `Enemy`, `Pattern`, `Widget`, `Pool` hierarchies (PLAN.md §6).
3. **Abstract classes and polymorphism:** these bases are `abc.ABC` with `@abstractmethod`s, used through the base type.
4. **UML:** run `tools/gen_uml.sh` (`pyreverse -o mmd -p bullethell src/bullethell -d docs/uml`). Check that the output includes the hierarchies above. The author tidies the layout in draw.io (import Mermaid).
5. **Design write-up** in `docs/report/`: why objects for logic and arrays for bulk data, with the benchmark numbers that justify it.

At the end of a milestone: tick the checklist in PLAN.md §2, regenerate the UML if classes changed, and note anything missing.

Never add OOP structure to a hot path to satisfy the checklist. Put it in cold paths, where it costs nothing.
