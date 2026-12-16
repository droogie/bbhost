// The cloth above 60, frame-rate independent: each of the six constraint
// operators' dead hkMonitorStream timer block (its JAE and the 23 bytes it
// skips, which end where the stored stiffness is read back and broadcast)
// becomes s' = s (A + B s), the stored stiffness scaled in place - A = r and
// B = 1 - r at 0x4d3bd00 / 0x4d3bd04, r = 60 dt (at most 1). That is
// 1 - (1 - s)^r to second order: r s for a soft constraint, 1 for a rigid one
// (the 90 FPS++ caves' (60 dt)^2 x s took a rigid one to a quarter at 120).
// xmm1 is free at each (the next use is a call or a write). Address (Binary
// Ninja), old bytes (the eboot's), new bytes. Generated from ninety_fps_sites.inc.
    {0x00b20e12, "7317488d050def08044889010f318941084883c11048894b08", "c5fa590deaae2104c5f2580ddeae2104c5fa59c1c5fa1145a0"},
    {0x00b2b322, "7317488d05e85d08044889010f318941084883c11048894b08", "c5fa590dda092104c5f2580dce092104c5fa59c1c5fa1145a0"},
    {0x00b30b02, "7317488d05350808044889010f318941084883c11048894b08", "c5fa590dfab12004c5f2580deeb12004c5fa59c1c5fa1145a0"},
    {0x00b3873d, "7317488d058c9307044889010f318941084883c11049894d08", "c5fa590dbf352004c5f2580db3352004c5fa59c1c5fa1145b0"},
    {0x00b41f72, "7317488d0505fd06044889010f318941084883c11048894b08", "c5fa590d8a9d1f04c5f2580d7e9d1f04c5fa59c1c5fa114580"},
    {0x00b42112, "7317488d0595fb06044889010f318941084883c11048894b08", "c5fa590dea9b1f04c5f2580dde9b1f04c5fa59c1c5fa1145a0"},
