# Private phone-to-laptop GPU companion

This optional interface does not run the large models on the phone or on Vercel. It sends a chosen clip over an authenticated private connection to the owner's running laptop GPU and returns a temporary WAV. It does not change model quality, train a voice, upload recordings to a cloud inference provider, or expose the private dataset/history/training APIs.

## Local verification (no network exposure)

1. Start the existing local GPU backend with Start-Research-Pilot.bat.
2. Run Start-Mobile-Companion.bat. It binds only to 127.0.0.1:8766, displays a random session access code, and does not create any tunnel.
3. Open http://127.0.0.1:8766 on the laptop. Enter the access code. Choose an available method, record or upload a clip of up to 30 seconds, convert, review the transcript where supported, and download the WAV.
4. Close the companion console when finished. The access code is different on each launch; no voice history is saved and no API proxy exposes arbitrary local paths.

## Optional private HTTPS access from a real phone

Only activate this route if the owner has explicitly agreed to set up private networking on both the laptop and phone. One option is [Tailscale Serve](https://tailscale.com/docs/features/tailscale-serve), configured on a personal tailnet with access restricted to the owner's devices. Install the official client on both devices, sign in to the owner's account, and verify the device membership and access policy. This requires the owner to complete any new sign-in or account terms. Do not enable public Funnel, router port forwarding, broad firewall access or a public reverse proxy. Tailscale may use an encrypted relay; speech inference remains on the laptop. The [HTTPS certificate guidance](https://tailscale.com/docs/how-to/set-up-https-certificates) explains that certificate names may appear in public certificate transparency logs.

After verifying port 8443 is unused in the private Serve configuration, set up an isolated proxy:

```text
tailscale serve status
tailscale serve --bg --https=8443 http://127.0.0.1:8766
```

Open only the exact private HTTPS URL shown by Tailscale on the phone. Enter the access code displayed on the laptop. Keep both devices on the owner's tailnet and the local GPU backend and companion running. Verify that the URL is not accessible when the phone disconnects from the tailnet. To stop just this Serve mapping, after checking it is the mapping you created:

```text
tailscale serve --bg --https=8443 http://127.0.0.1:8766 off
```

See [official Serve CLI documentation](https://tailscale.com/docs/reference/tailscale-cli/serve). Do not use a reset command that would affect unrelated services.

Neither Tailscale installation nor external networking is required for the existing Vercel browser methods. This project does not automatically install external networking software or configure any private network.

## Verified implementation checks, 27 December 2026

- Authenticated loopback gateway: rejects missing/incorrect code, excludes private history and dataset routes, rejects unowned job IDs, forces save=false, bounds request size, and cleans up converted jobs.
- Live existing RTX 3050 local API: same licensed synthetic test clip, 2.2760625s input and 2.2760625s output, valid DSP and all three residual GPU pilot WAVs. Local processing measurements: DSP 0.012s, residual CNN 4.198s, residual Conformer 1.227s, residual proposed 4.246s. These are local processing values, not network or physical-phone latency.
- Actual browser viewport 375px: no horizontal overflow; code connection succeeded, GPU method list showed the installed pilots and disabled real-data gates. Generic reviewed Hindi phrase generated playable 2.042563s audio (readyState 4), displayed 1.019s local processing, and enabled WAV download.
- A real physical phone and tailnet connection have NOT been tested. Network activation remains optional and unconfigured. Real Hindi accuracy and same-speaker tone remain pending real consented paired data.
