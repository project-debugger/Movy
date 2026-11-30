/* the scripted input both runtimes play for the parity test: time (s) -> input */
static void script_at(double t, movy_input *in) {
  memset(in, 0, sizeof *in);
  if (t < 1) return;                                                    /* stand */
  if (t < 4) { in->move[1] = 1; in->gait = MOVY_WALK; return; }        /* walk forward */
  if (t < 6) { in->move[0] = 1; in->gait = MOVY_WALK; return; }        /* turn and walk along +x */
  if (t < 8) { in->move[0] = 1; in->gait = MOVY_JOG; return; }         /* jog */
  if (t < 9) { in->move[0] = 1; in->gait = MOVY_JOG; in->jump = t < 8.02; return; } /* jump */
  if (t < 11) { in->move[0] = 0.7f; in->move[1] = -0.7f; in->gait = MOVY_SPRINT; return; }
  if (t < 12) return;                                                   /* stop */
  if (t < 14) { in->move[1] = 1; in->gait = MOVY_CROUCH; return; }     /* crouch-walk */
  if (t < 16) { in->move[0] = 1; in->face[1] = 1; in->gait = MOVY_WALK; return; } /* strafe */
  if (t < 17) { in->move[0] = 0.6f; in->move[1] = 0.6f; in->face[1] = 1; in->gait = MOVY_JOG; return; } /* diagonal */
  /* from 17 s in a movement style (the parity test sets it at 17 s): stand, walk, turn, run, side-step, stop */
  if (t < 18) return;
  if (t < 20) { in->move[1] = 1; in->gait = MOVY_WALK; return; }
  if (t < 21.5) { in->move[0] = -1; in->gait = MOVY_WALK; return; }
  if (t < 23) { in->move[0] = -1; in->gait = MOVY_RUN; return; }
  if (t < 24.5) { in->move[1] = 1; in->face[0] = -1; in->gait = MOVY_WALK; return; }
  if (t < 26.5) { in->move[1] = 1; in->gait = MOVY_CROUCH; return; } /* crouch-walk, keeping the style's arms */
}
#define SCRIPT_END 27.0
#define SCRIPT_STYLE_AT 17.0
