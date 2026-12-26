"use client"

// A modal sheet in a page's own look, on ui-sdk's Dialog (2 December). It replaces the hand-rolled ones (a veil div
// wrapping a role="dialog" div, its own Escape listener, focus trap and scroll lock): ui-sdk opens the sheet in the top
// layer, makes the page inert, traps focus, closes on Escape or a press on the veil, and hands focus back to whatever
// had it. The page keeps its own classes: `veil` goes on the backdrop, `className` on the sheet, which `.uimodal`
// (global.css) centres.
import * as React from "react"
import { Dialog, DialogBackdrop, DialogContent, DialogViewport } from "@ui-sdk/react/dialog"
import { cn } from "../../lib/utils"

type ContentProps = Omit<React.ComponentProps<typeof DialogContent>, "children" | "className">

export type ModalProps = ContentProps & {
  open: boolean
  onClose: () => void
  /** the backdrop's classes, in place of the default veil */
  veil?: string
  className?: string
  /** false keeps Escape and a press on the veil from closing it */
  dismissible?: boolean
  /** "trap-focus" leaves the page scrollable and clickable behind it */
  modal?: true | "trap-focus"
  children?: React.ReactNode
}

export function Modal({ open, onClose, veil, className, dismissible, modal, keepMounted, children, ...content }: ModalProps) {
  return (
    <Dialog open={open} onOpenChange={(next) => { if (!next) onClose() }} dismissible={dismissible} modal={modal}>
      <DialogBackdrop className={cn("uiveil", veil)} />
      <DialogViewport className="uimodal-viewport" keepMounted={keepMounted}>
        <DialogContent className={cn("uimodal", className)} {...content}>
          {children}
        </DialogContent>
      </DialogViewport>
    </Dialog>
  )
}

export { DialogClose as ModalClose, DialogTitle as ModalTitle, DialogDescription as ModalDescription, DialogViewport as ModalViewport } from "@ui-sdk/react/dialog"
