"use client";

import { useEffect, useRef, useState, type FormEvent } from "react";

export default function EmailEntryModal({
  onContinue,
}: {
  onContinue: (email: string) => void;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [email, setEmail] = useState("");

  useEffect(() => {
    const element = dialog.current;
    if (!element) return;
    element.showModal();
    return () => element.close();
  }, []);

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    onContinue(email.trim());
  }

  return (
    <dialog
      ref={dialog}
      aria-labelledby="email-modal-title"
      aria-describedby="email-modal-description"
      onCancel={(event) => {
        event.preventDefault();
        onContinue("");
      }}
      className="m-auto max-h-[calc(100dvh_-_2rem)] w-[calc(100%_-_2rem)] max-w-md rounded-3xl border border-slate-200 bg-white p-6 text-slate-800 shadow-xl backdrop:bg-slate-900/55 backdrop:backdrop-blur-sm sm:p-8"
    >
      <form onSubmit={handleSubmit} className="space-y-5">
        <div className="space-y-2">
          <p className="text-xs font-semibold uppercase tracking-wider text-cyan-700">Manifest 2027</p>
          <h2 id="email-modal-title" className="text-2xl font-bold tracking-tight">Add your email</h2>
          <p id="email-modal-description" className="text-sm text-slate-600">
            Enter an email address to open a prefilled draft after your chat.
          </p>
        </div>
        <div className="space-y-1.5">
          <label htmlFor="entry-email" className="block text-sm font-semibold">Email address</label>
          <input
            id="entry-email"
            type="email"
            autoComplete="email"
            maxLength={254}
            required
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            placeholder="you@example.com"
            className="w-full rounded-xl border border-slate-300 px-3.5 py-2.5 text-sm focus:outline-2 focus:outline-cyan-600"
          />
        </div>
        <div className="flex flex-col gap-2">
          <button type="submit" className="rounded-xl bg-slate-900 px-4 py-2.5 text-sm font-semibold text-white hover:bg-slate-800">
            Continue
          </button>
          <button type="button" onClick={() => onContinue("")} className="rounded-xl px-4 py-2 text-sm font-semibold text-slate-600 hover:bg-slate-50">
            Continue without email
          </button>
        </div>
      </form>
    </dialog>
  );
}
