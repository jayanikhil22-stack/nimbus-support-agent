"use client";

import type { CustomerState, DemoCustomer } from "@/lib/types";

const TIER_STYLE: Record<string, string> = {
  starter: "bg-zinc-100 text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300",
  pro: "bg-indigo-100 text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300",
  enterprise: "bg-violet-100 text-violet-700 dark:bg-violet-950 dark:text-violet-300",
};

/** Who the agent is talking to. Lives on the server session, so chat and voice see the same state. */
export function CustomerBadge({ customer }: { customer: CustomerState | null }) {
  if (!customer?.verified) {
    return (
      <span className="ml-2 hidden items-center gap-1 rounded-full border border-dashed border-zinc-300 px-2.5 py-1 text-[11px] text-zinc-500 sm:flex dark:border-zinc-700">
        <span aria-hidden>🔒</span> Not verified
      </span>
    );
  }
  const contract = customer.contract_status;
  return (
    <span
      className="ml-2 hidden items-center gap-1.5 rounded-full bg-emerald-50 px-2.5 py-1 text-[11px] text-emerald-800 sm:flex dark:bg-emerald-950/50 dark:text-emerald-300"
      title={`Verified ${customer.customer_id}. Checked this session: ${customer.checked.join(", ") || "nothing yet"}`}
    >
      <span aria-hidden>✓</span>
      <span className="font-medium">{customer.name}</span>
      <span className="text-emerald-700/70 dark:text-emerald-400/70">{customer.company}</span>
      {customer.tier && <span className={`rounded px-1.5 py-px font-medium capitalize ${TIER_STYLE[customer.tier] ?? ""}`}>{customer.tier}</span>}
      {contract && (
        <span
          className={`rounded px-1.5 py-px ${
            contract === "active" ? "text-emerald-700 dark:text-emerald-300" : "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300"
          }`}
        >
          contract {contract.replace("_", " ")}
        </span>
      )}
    </span>
  );
}

/** Fictional accounts for trying the tool chain; each one exercises a different path. */
export function DemoAccounts({
  customers,
  onUse,
  compact = false,
}: {
  customers: DemoCustomer[];
  onUse: (c: DemoCustomer) => void;
  compact?: boolean;
}) {
  if (!customers.length) return null;
  return (
    <details
      className={`rounded-xl border border-zinc-200 bg-white text-left dark:border-zinc-800 dark:bg-zinc-900 ${
        compact ? "" : "mx-auto mt-6 max-w-xl"
      }`}
    >
      <summary
        className={`cursor-pointer font-medium text-zinc-700 dark:text-zinc-200 ${compact ? "px-3 py-1.5 text-xs" : "px-4 py-2.5 text-sm"}`}
      >
        Demo accounts (fictional) for identity verification
      </summary>
      <ul
        className={`divide-y divide-zinc-100 border-t border-zinc-100 dark:divide-zinc-800 dark:border-zinc-800 ${
          compact ? "max-h-48 overflow-y-auto" : ""
        }`}
      >
        {customers.map((c) => (
          <li key={c.customer_id} className="flex items-center gap-3 px-4 py-2 text-xs">
            <div className="min-w-0 flex-1">
              <div className="flex items-center gap-1.5">
                <span className="font-medium text-zinc-800 dark:text-zinc-100">{c.name}</span>
                <span className={`rounded px-1.5 py-px capitalize ${TIER_STYLE[c.tier] ?? ""}`}>{c.tier}</span>
              </div>
              <div className="truncate text-zinc-500">
                <code className="font-mono">{c.email}</code> · PIN <code className="font-mono">{c.pin}</code>
              </div>
              <div className="text-zinc-400">{c.scenario}</div>
            </div>
            <button
              type="button"
              onClick={() => onUse(c)}
              className="shrink-0 rounded-full border border-zinc-200 px-2.5 py-1 text-zinc-600 hover:border-indigo-300 hover:text-indigo-600 dark:border-zinc-700 dark:text-zinc-300"
            >
              Use
            </button>
          </li>
        ))}
      </ul>
    </details>
  );
}
