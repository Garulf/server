// Answers one JSON request per line on stdin with one JSON line on stdout.
const MAX_LOADED_PLAYERS = 4;
const encoder = new TextEncoder();
const loadedPlayers = new Map();

// stdout carries the answers, so a player script must not write to it
globalThis.console = new Proxy({}, { get: () => () => undefined });

function loadPlayer(url, code) {
  const solvers = { n: null, sig: null };
  Function("_result", code)(solvers);
  while (loadedPlayers.size >= MAX_LOADED_PLAYERS) {
    loadedPlayers.delete(loadedPlayers.keys().next().value);
  }
  loadedPlayers.set(url, solvers);
}

function solve(solver, challenges) {
  if (!solver) return { error: "The player has no function for this challenge" };
  try {
    return { solutions: Object.fromEntries(challenges.map((item) => [item, solver(item)])) };
  } catch (error) {
    return { error: String(error) };
  }
}

function answer(request) {
  if (request.player_code) loadPlayer(request.player_url, request.player_code);
  const solvers = loadedPlayers.get(request.player_url);
  if (!solvers) return { player_missing: true };
  return { results: request.challenges.map(({ type, values }) => solve(solvers[type], values)) };
}

function send(message) {
  let bytes = encoder.encode(JSON.stringify(message) + "\n");
  while (bytes.length) bytes = bytes.subarray(Deno.stdout.writeSync(bytes));
}

let pending = "";
for await (const chunk of Deno.stdin.readable.pipeThrough(new TextDecoderStream())) {
  const lines = chunk.split("\n");
  lines[0] = pending + lines[0];
  pending = lines.pop();
  for (const line of lines) {
    try {
      send(answer(JSON.parse(line)));
    } catch (error) {
      send({ error: String(error) });
    }
  }
}
