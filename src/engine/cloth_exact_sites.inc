// The cloth above 60: each of the six link constraint operators' dead
// hkMonitorStream timer block (its JAE and the 23 bytes it skips, which end
// where the strength the solver called it with is read back and broadcast)
// becomes s' = s / (A + B s), A at 0x4d3bd00 and B at 0x4d3bd04 - s is the
// solver's 1.0, so s' is a multiplier on the set's links (frame_rate.cpp
// cloth_scalars says what it is).
// xmm1 is free at each (the next use is a call or a write). Address (Binary
// Ninja), old bytes (the eboot's), new bytes: vmulss xmm1, xmm0, [B];
// vaddss xmm1, xmm1, [A]; vdivss xmm0, xmm0, xmm1; vmovss [rbp-..], xmm0.
// Generated from ninety_fps_sites.inc.
    {0x00b20e12, "7317488d050def08044889010f318941084883c11048894b08", "c5fa590deaae2104c5f2580ddeae2104c5fa5ec1c5fa1145a0"},
    {0x00b2b322, "7317488d05e85d08044889010f318941084883c11048894b08", "c5fa590dda092104c5f2580dce092104c5fa5ec1c5fa1145a0"},
    {0x00b30b02, "7317488d05350808044889010f318941084883c11048894b08", "c5fa590dfab12004c5f2580deeb12004c5fa5ec1c5fa1145a0"},
    {0x00b3873d, "7317488d058c9307044889010f318941084883c11049894d08", "c5fa590dbf352004c5f2580db3352004c5fa5ec1c5fa1145b0"},
    {0x00b41f72, "7317488d0505fd06044889010f318941084883c11048894b08", "c5fa590d8a9d1f04c5f2580d7e9d1f04c5fa5ec1c5fa114580"},
    {0x00b42112, "7317488d0595fb06044889010f318941084883c11048894b08", "c5fa590dea9b1f04c5f2580dde9b1f04c5fa5ec1c5fa1145a0"},
// The two volume constraints (shape matching: the cloth pulled toward its
// modelled shape, a cape's flared cone), MX at 0xb70e4a and the single one at
// 0xb6c866, in the same dead timer blocks: the strength they are called with
// (xmm0, still in it there) times the float at 0x4d3bd08, stored back where
// the function keeps it ([rsp+0x30], [rbp-0x44]):
// vmulss xmm0, xmm0, [0x4d3bd08]; vmovaps/vmovss [..], xmm0; nops.
    {0x00b70e4a, "7317488d05e92404044889010f318941084883c11048894e08", "c5fa5905b6ae1c04c5f8294424300f1f8400000000000f1f00"},
    {0x00b6c866, "7317488d059f6704044889010f318941084883c11048894e08", "c5fa59059af41c04c5fa1145bc0f1f8400000000000f1f4000"},
// The three link solvers of the sets without MX batches, which the 90 FPS++
// list left out (their stiffness never scaled above 60 - a cape's standard
// links among them): the strength the solver calls them with, kept at [rsp]
// and read back after the timer block, times the links' multiplier at
// 0x4d3bd0c: vmulss xmm0, xmm0, [0x4d3bd0c]; vmovss [rsp], xmm0; nops.
    {0x00b422f6, "7317488d05e1f906044889060f318946084883c61048897108", "c5fa59050e9a1f04c5fa1104240f1f8400000000000f1f4000"},  // Solve Links (standard)
    {0x00b46516, "7317488d0551b906044889060f318946084883c61048897108", "c5fa5905ee571f04c5fa1104240f1f8400000000000f1f4000"},  // Solve Bend Links
    {0x00b30906, "7317488d05f40908044889060f318946084883c61049897008", "c5fa5905feb32004c5fa1104240f1f8400000000000f1f4000"},  // Solve Compressible Links
