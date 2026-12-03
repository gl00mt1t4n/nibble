#pragma once

namespace nibble {

// nibble-cli entry point: inspect | tokenize | generate | dump-logits | benchmark.
// Returns the process exit code; errors are printed to stderr.
int run_cli(int argc, char **argv);

}  // namespace nibble
