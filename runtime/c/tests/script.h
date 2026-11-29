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
}
