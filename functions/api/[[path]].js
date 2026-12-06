/**
 * Cloudflare Pages Function: same-origin API gateway for Campus Vision AI.
 * Keeps the existing Python YOLO/OpenCV/ByteTrack/Re-ID backend on Render.
 * Configure API_ORIGIN in Pages production and preview variables.
 */
export async function onRequest({ request, env }) {
  let apiOrigin;
  try {
    apiOrigin = new URL(env.API_ORIGIN || "");
    if (
      apiOrigin.protocol !== "https:" ||
      !apiOrigin.hostname ||
      apiOrigin.username ||
      apiOrigin.password
    ) {
      throw new Error("API_ORIGIN must be a valid HTTPS origin.");
    }
  } catch {
    return Response.json(
      { detail: "Cloudflare API gateway is not configured. Set API_ORIGIN to the Render HTTPS service origin." },
      { status: 503, headers: { "Cache-Control": "no-store" } },
    );
  }

  const incoming = new URL(request.url);
  const upstream = new URL(incoming.pathname + incoming.search, apiOrigin.origin);
  const headers = new Headers(request.headers);
  headers.delete("host");
  headers.set("X-Forwarded-Host", incoming.host);
  headers.set("X-Forwarded-Proto", "https");
  // Keep the Render API credential server-side in Cloudflare Pages secrets.
  if (env.API_ACCESS_TOKEN) headers.set("Authorization", `Bearer ${env.API_ACCESS_TOKEN}`);

  try {
    const upstreamRequest = new Request(upstream.toString(), {
      method: request.method,
      headers,
      body: ["GET", "HEAD"].includes(request.method) ? undefined : request.body,
      redirect: "manual",
    });
    const response = await fetch(upstreamRequest);
    const responseHeaders = new Headers(response.headers);
    responseHeaders.set("Cache-Control", "no-store");
    responseHeaders.set("X-Content-Type-Options", "nosniff");
    responseHeaders.set("Referrer-Policy", "strict-origin-when-cross-origin");
    return new Response(response.body, {
      status: response.status,
      statusText: response.statusText,
      headers: responseHeaders,
    });
  } catch {
    return Response.json(
      { detail: "Campus Vision Python API is unavailable. Check the configured backend service." },
      { status: 502, headers: { "Cache-Control": "no-store" } },
    );
  }
}
