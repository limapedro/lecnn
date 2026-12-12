# EmbedSpv.cmake -DIN_SPV=... -DOUT_HEADER=... -DVAR_NAME=...
# Packs 4 file bytes into one little-endian uint32 word: bytes b0 b1 b2 b3 -> 0xb3b2b1b0
file(READ "${IN_SPV}" _hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])([0-9a-f][0-9a-f])" "0x\\4\\3\\2\\1," _body "${_hex}")
file(WRITE "${OUT_HEADER}" "static const uint32_t ${VAR_NAME}[] = {${_body}};\n")
