Run the examples
================

Download the :download:`complete example script <../examples/workflows.py>`
and run it from the same directory:

.. code-block:: bash

   python -m pip install pypbasex matplotlib
   python workflows.py --output pypbasex-figures

The excerpt below shows the core inversion workflow. In standard use,
``transform()`` handles sampling internally; the downloadable script also
calls the sampling helper directly to plot the intermediate radial curves.

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-analysis
   :end-before: # end-analysis
