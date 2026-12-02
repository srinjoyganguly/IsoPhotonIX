// These regression suites exercise the original scientific workspaces.
module.exports = base => {
  const route = new URL(base);
  route.searchParams.set('workspace', 'legacy');
  return route.href;
};
