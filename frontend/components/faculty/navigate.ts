/** Leaves the app for another address (here: Cloudflare Access's sign-out). A module so tests can replace it. */
export function navigate(url: string): void {
  window.location.assign(url);
}
